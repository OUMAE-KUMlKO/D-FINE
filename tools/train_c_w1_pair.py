"""Paired W1 continuation. Both arms use wide G5. Only C admission differs during training."""
import argparse
import copy
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.train_g5_wide_band_pair import (
    ARMS, BATCHES_PER_EPOCH, make_paired_models, make_optimizer, capture_torch_rng,
    restore_torch_rng, same_torch_rng, evidence_context, evidence_spec, gradient_evidence,
    paired_optimizer_step, snapshot_frozen_state, check_frozen_state, set_training_mode,
)
from tools.train_c_level_stage2 import LevelContext, regather, LevelSelection
from tools.c_level_query_prior import admission_pool, load_query_prior, level_c_with_admission
from src.misc import dist_utils
from tools.evaluate_c_native_anchor_pair import evaluate_model
from tools.train_boundary_query import guard_raw_losses, write_json
from tools.train_query_full80 import criterion_fp32_inputs

# Keep the paired update helper's internal arm labels. Both use the same wide evidence.
LABEL = {'control': 'N', 'wide': 'S'}
DATA_EPOCH = 88


def wide_state(ck,i):
    if (ck['arm']!='wide' or ck['completed_epochs']!=i or ck['evaluation_component']!='model'
            or ck['cache_mode']!='shared_evidence' or ck['evidence_mode']!='wide_band'
            or ck['wide_band_step_px']!=2. or len(ck['metrics'])!=12):
        raise ValueError('Not a calibrated single-model wide-band checkpoint')
    return ck['model']

def load(args,i,device):
    from src.core import YAMLConfig
    from tools.query_boundary_content_live import install_boundary_content
    cfg=YAMLConfig(str(args.config))
    cfg.yaml_cfg['HGNetv2']['pretrained']=False
    torch.manual_seed(0)
    model=cfg.model
    install_boundary_content(model)
    path=args.weights/f'epoch_{i:02d}.pth'
    ck=torch.load(path,map_location='cpu',weights_only=False)
    state=wide_state(ck,i)
    model.load_state_dict(state,strict=True)
    if (len(state)!=1284 or len(model.refiner.heads)!=6 or not model.first_sampling_enabled
            or not model.boundary_content.enabled or model.frontend.num_queries!=300
            or model.frontend.pool_size!=1200 or cfg.criterion.weight_dict.get('loss_ddf',0.)
            or getattr(model,'requires_gt',False)):
        raise RuntimeError('Model mismatch')
    model.float().eval().requires_grad_(False)
    model.checkpoint_strips=False
    meta=dict(checkpoint=str(path),component='model',stored_metrics=ck['metrics'],epoch=ck['epoch'],
              completed_epochs=ck['completed_epochs'],data_epoch=ck['data_epoch'])
    return cfg,model.to(device),meta


def verify_images(module,args,kwargs):
    if len(args)!=1 or not isinstance(args[0],torch.Tensor) or args[0].shape[1:]!=(3,640,640) or kwargs:
        raise ValueError('Image-only verification failed')

def verify_members(module,args,out):
    p=out['pool']
    idx=p['ids'].gather(1,p['selected_local']).sort(1).values
    if idx.shape[1]!=300 or (idx[:,1:]==idx[:,:-1]).any():
        raise ValueError('Invalid members')


class AdmissionTraining(LevelContext):
    def __init__(self, model, device):
        super().__init__(model, LevelSelection.load('level').to(device))
        self.w = load_query_prior(device, source='W1')

    @torch.no_grad()
    def choose(self, module, args, out):
        if args[1].shape[1] != 8400 or args[3].shape[-2:] != (80, 80):
            raise ValueError('Expected 640 input')
        pool = out['pool']
        old = pool['selected_local']
        with torch.autocast('cuda', enabled=False):
            p = {k: pool[k].detach().float()
                 for k in ('boxes', 'base_logits', 'logits', 'selected_boundary_evidence')}
            p.update(ids=pool['ids'], selected_local=old)
            selected = self.selector(admission_pool(p, self.raw.detach().float(), self.w))
        updated = regather(out, self.raw, selected)
        verify_members(module, args, updated)
        was_selected = torch.zeros_like(pool['ids'], dtype=torch.bool).scatter_(1, old, True)
        self.count += int((~was_selected.gather(1, selected)).sum())
        self.calls += 1
        self.raw = None
        return updated


def contrasts(rows, frozen):
    def delta(a,b):
        return [100*(x-y) for x,y in zip(a,b)]
    return dict(adaptation=delta(rows['SS'],rows['NS']), inference=delta(rows['NS'],rows['NN']),
                net=delta(rows['SS'],rows['NN']), vs_frozen=delta(rows['SS'],frozen),
                train_only=delta(rows['SN'],rows['NN']), switch=delta(rows['SS'],rows['SN']))


def train_batch(models, parallel, criteria, optimizers, scalers, images, targets,
                data_epoch, batch, inspect_gradients=False):
    rng_before = capture_torch_rng()
    rows, finite = {}, True
    for arm in ARMS:
        if arm == 'wide':
            restore_torch_rng(rng_before)
        optimizer, scaler = optimizers[arm], scalers[arm]
        optimizer.zero_grad(set_to_none=True)
        with evidence_context(models[arm], 'wide', checkpoint_encoding=True) as (cache, band):
            with torch.autocast(device_type='cuda'):
                predictions = parallel[arm](images, targets=targets)
            stats = models[arm].boundary_content.last_stats
            if not stats.get('dn_exact') or stats.get('dn_queries', 0) <= 0 or not stats.get('enabled'):
                raise RuntimeError('Expected the original enabled content bridge and exact nonempty DN prefix')
            with torch.autocast(device_type='cuda', enabled=False):
                losses = criteria[arm](predictions, targets, epoch=data_epoch, step=batch,
                    global_step=data_epoch*BATCHES_PER_EPOCH+batch, epoch_step=BATCHES_PER_EPOCH)
            if not any('aux' in key for key in losses) or not any('dn' in key for key in losses):
                raise RuntimeError('Original auxiliary and DN supervision must both remain present')
            loss = sum(losses.values())
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite full criterion; neither arm has updated this batch')
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norms = {}
        for component in ('decoder', 'g5'):
            parameters = [parameter for group in optimizer.param_groups if group['component'] == component
                          for parameter in group['params']]
            norms[component] = float(torch.nn.utils.clip_grad_norm_(parameters, .1))
        finite = finite and all(math.isfinite(value) for value in norms.values())
        rows[arm] = dict(loss=float(loss.detach()), dn_queries=stats['dn_queries'], dn_prefix_exact=True)
        if inspect_gradients:
            execution = dict(cache=cache.report(), cache_count_scope='forward only')
            if band is not None:
                execution.update(wide_band=band.report(), wide_band_count_scope='forward and backward recompute')
                if execution['wide_band']['encode_calls'] <= execution['wide_band']['forwards']:
                    raise RuntimeError('Expected wide-band encoding during backward recomputation')
            rows[arm].update(gradient_evidence(models[arm], norms), execution=execution,
                             loss_keys=sorted(losses))
        if arm == 'control':
            rng_after = capture_torch_rng()
        elif not same_torch_rng(rng_after, capture_torch_rng()):
            raise RuntimeError('Control/wide consumed different CPU/CUDA random trajectories')
        del predictions, losses, loss
    flag = torch.tensor(int(finite), dtype=torch.int32, device=images.device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    # The shared update helper expects its original second-arm key.
    stepped = paired_optimizer_step(
        dict(control=optimizers['control'], shared=optimizers['wide']),
        dict(control=scalers['control'], shared=scalers['wide']), bool(flag.item()))
    return rows, stepped


def run(args):
    dist_utils.setup_distributed(seed=0)
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    if dist_utils.get_world_size() != 8:
        raise RuntimeError('Expected one eight-GPU node')
    root = args.output
    probe = args.phase == 'preflight'
    main = dist_utils.is_main_process()
    if main and probe:
        root.mkdir(exist_ok=False)
    torch.distributed.barrier()
    def record(name, obj):
        if main:
            write_json(root / (name+'.json'), obj)
    def status(stage, **values):
        row = dict(stage=stage, phase=args.phase, **values)
        record('status',row)
        if main:
            print(json.dumps(row),flush=True)

    cfg,raw,meta = load(args,1,torch.device('cpu'))
    if meta['data_epoch']+1 != DATA_EPOCH:
        raise RuntimeError('Wrong continuation epoch')
    if not probe:
        prior = json.loads((root/'preflight.json').read_text())
        if not prior['passed'] or prior['checkpoint']!=meta['checkpoint'] or (root/'settings.json').exists():
            raise RuntimeError('Require separate fresh preflight and no previous run')
    models,scopes = make_paired_models(raw)
    for scope in scopes.values():
        scope.update(evidence_spec('wide'))
    frozen = {a:snapshot_frozen_state(m) for a,m in models.items()}
    criteria = dict(control=cfg.criterion,wide=copy.deepcopy(cfg.criterion))
    for arm, model in models.items():
        model.float().to(device)
        criterion = criteria[arm].to(device)
        criterion.register_forward_pre_hook(criterion_fp32_inputs,with_kwargs=True)
        guard_raw_losses(getattr(criterion,'base_criterion',criterion))

    expected = json.loads((ROOT/'configs/query_research/c_w1_pair_reference.json').read_text())
    if not probe:
        val = dist_utils.warp_loader(cfg.val_dataloader,shuffle=False)

    @torch.no_grad()
    def evaluate_point(step):
        rng = capture_torch_rng()
        cases = {}
        for arm,model in models.items():
            model.eval()
            criterion = criteria[arm].eval()
            for policy in ('N','S') if step else (LABEL[arm],):
                key = LABEL[arm]+policy
                status('evaluation',step=step,case=key)
                hook = level_c_with_admission(model,admission_prior='W1') if policy=='S' else nullcontext()
                with model.register_forward_pre_hook(verify_images,with_kwargs=True), \
                        model.frontend.register_forward_hook(verify_members), hook:
                    row = evaluate_model(cfg,model,criterion,val,device,meta['epoch'])
                values = row['metrics12']
                if row['unique_evaluated_images']!=548 or (not step and values!=expected[key]):
                    raise RuntimeError(f'Initial replay or coverage failed for {key}: {values}')
                cases[key] = values
                record(f'step_{step}_{key}',dict(metrics12=values,images=548,query_count=300,
                       training_policy=LABEL[arm],inference_policy=policy,execution=row['execution']))
            set_training_mode(model)
            criterion.train()
            check_frozen_state(model,frozen[arm])
        restore_torch_rng(rng)
        return cases

    checkpoint = torch.load(meta['checkpoint'],map_location='cpu',weights_only=False)
    optimizers,scalers,parallel = {},{},{}
    success = {a:0 for a in ARMS}
    for arm,model in models.items():
        if scopes[arm]['trainable_names'] != checkpoint['training_scope']['trainable_names']:
            raise ValueError('Trainable names differ from W1')
        opt = make_optimizer(model,cfg.yaml_cfg['optimizer'],5e-6,5e-5)
        def schema(groups):
            return [(g['component'],g['lr'],g['weight_decay'],len(g['params'])) for g in groups]
        if schema(opt.param_groups)!=schema(checkpoint['optimizer']['param_groups']):
            raise RuntimeError('W1 optimizer layout changed')
        opt.load_state_dict(copy.deepcopy(checkpoint['optimizer']))
        scaler = copy.deepcopy(cfg.scaler)
        scaler.load_state_dict(copy.deepcopy(checkpoint['scaler']))
        if (len(opt.state)!=252 or any(int(s['step'])!=404 for s in opt.state.values())
                or scaler.state_dict()!=checkpoint['scaler']):
            raise RuntimeError('W1 optimizer or AMP state not restored')
        def mark(_opt,_args,_kwargs,a=arm):
            success[a] += 1
        opt.register_step_post_hook(mark)
        optimizers[arm],scalers[arm] = opt,scaler
    del checkpoint
    if not probe:
        initial = evaluate_point(0)
        record('initial',dict(exact=True,metrics12=initial))
    for arm,model in models.items():
        set_training_mode(model)
        criteria[arm].train()
        parallel[arm] = dist_utils.warp_model(model,sync_bn=False,find_unused_parameters=True)
    loader = dist_utils.warp_loader(cfg.train_dataloader,shuffle=True)
    if (len(loader.dataset),len(loader),loader.batch_size,loader.collate_fn.stop_epoch,
            loader.collate_fn.base_size)!=(6471,BATCHES_PER_EPOCH,2,72,640):
        raise ValueError('Unexpected data protocol')
    ctx = AdmissionTraining(models['wide'],device)
    if not probe:
        record('settings',dict(initialization=meta,seed=0,source=str(ROOT),config=str(args.config),
            optimizer_restored=True,optimizer_state_count=252,groups=schema(optimizers['control'].param_groups),
            scaler=scalers['control'].state_dict(),preflight_discarded=True,rng_resumed=False,
            data_epoch=DATA_EPOCH,steps=[202,404],global_batch=16,train_scope=scopes['control'],
            keys='first letter training, second evaluation. N original, S W1 admission and eval-only W1 final ranking',
            component='model',ema=False,images_only_eval=True,backend_eval='FP32, 25123 defaults',
            backend_train='W1 AMP, no TF32, cuDNN benchmark',prior=ctx.w.tolist()))
    loader.generator = torch.Generator().manual_seed(dist_utils.get_rank())
    dist_utils.setup_seed(0)
    loader.set_epoch(DATA_EPOCH)
    loader.sampler.set_epoch(DATA_EPOCH)
    skipped = 0
    start = time.monotonic()
    probe_rows,history = [],{}
    status('training',step=0)
    for batch,(images,targets) in enumerate(loader):
        step = batch+1
        if tuple(images.shape)!=(2,3,640,640):
            raise ValueError('Expected 2 images per GPU')
        images = images.to(device)
        targets = [{k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in t.items()} for t in targets]
        before = dict(success)
        with torch.backends.cudnn.flags(enabled=True,benchmark=True,deterministic=False,allow_tf32=False), ctx:
            rows,stepped = train_batch(models,parallel,criteria,optimizers,scalers,images,targets,
                                       DATA_EPOCH,batch,inspect_gradients=probe)
        if ctx.calls!=step or any(success[a]!=before[a]+int(stepped) for a in ARMS):
            raise RuntimeError('Missing C handoff or optimizer update')
        skipped += int(not stepped)
        if probe:
            if not stepped:
                raise RuntimeError('Preflight update skipped')
            probe_rows.append(rows)
        if step%50==0:
            status('training',step=step,updates=success,skips=skipped,seconds=time.monotonic()-start)
        if step not in ((2,) if probe else (202,404)):
            continue
        for arm in ARMS:
            check_frozen_state(models[arm],frozen[arm])
        reports = dist_utils.all_gather(dict(rank=dist_utils.get_rank(),steps=step,updates=success,
            skipped=skipped,changed_members=ctx.count,images=2*step,frozen_exact=True,batches=probe_rows))
        if len(reports)!=8 or any(r['changed_members']<=0 or r['updates']!=success for r in reports):
            raise RuntimeError('Rank divergence or no change in membership')
        if probe:
            record('preflight',dict(passed=True,checkpoint=meta['checkpoint'],ranks=reports,discarded=True))
            break
        cases = evaluate_point(step)
        comparison = dict(step=step,metrics12=cases,delta_points=contrasts(cases,expected['SS']),ranks=reports)
        history[step] = comparison
        if main:
            for a,m in models.items():
                tag = LABEL[a]
                torch.save(dict(model=m.state_dict(),optimizer=optimizers[a].state_dict(),
                    scaler=scalers[a].state_dict(),training_policy=tag,training_scope=scopes[a],
                    source_checkpoint=meta['checkpoint'],step=step,data_epoch=DATA_EPOCH,
                    updates=success[a],skipped=skipped,metrics12={k:v for k,v in cases.items() if k[0]==tag}),
                    root/f'{tag}_{step}.pth')
        record(f'comparison_step_{step}',comparison)
        torch.distributed.barrier()
    if not probe:
        if set(history)!={202,404}:
            raise RuntimeError('Missing measurements')
        record('final_comparison',dict(initial=initial,history=history,preflight_discarded=True))
    status('complete',step=step,updates=success,skips=skipped)
    dist_utils.cleanup()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('config','weights','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--phase',choices=['preflight','train'],required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
