"""Paired warm introduction of W1 admission from the original shared-G5 best EMA."""
import argparse
import copy
import json
import os
import sys
import time
import traceback
from contextlib import ExitStack
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.train_c_schedule_batch import AdmissionTraining, ARMS, train_batch, exposure
from tools.train_g5_wide_band_pair import (
    BATCHES_PER_EPOCH, make_paired_models, make_optimizer, evidence_spec, snapshot_frozen_state,
    check_frozen_state, set_training_mode, capture_torch_rng, restore_torch_rng,
)
from src.misc import dist_utils
from tools.train_c_w1_pair import verify_images, verify_members
from tools.c_level_query_prior import level_c_with_admission
from tools.evaluate_c_native_anchor_pair import evaluate_model
from tools.train_boundary_query import guard_raw_losses, write_json
from tools.train_query_full80 import criterion_fp32_inputs
from tools.c_claim_rank import claim_rank, load_claim_rank
from tools.query_boundary_content_live import install_boundary_content
from src.core import YAMLConfig

LABEL={'control':'N','wide':'S','ramp':'G','mixed':'M'}
DATA_EPOCH=87
STEPS=(101,202,303,404)

def load_pair(args):
    cfg=YAMLConfig(str(args.config))
    cfg.yaml_cfg['HGNetv2']['pretrained']=False
    torch.manual_seed(0)
    raw=cfg.model
    install_boundary_content(raw)
    if (len(raw.refiner.heads)!=6 or not raw.first_sampling_enabled or not raw.boundary_content.enabled
        or raw.frontend.num_queries!=300 or raw.frontend.pool_size!=1200
        or cfg.criterion.weight_dict.get('loss_ddf',0.) or getattr(raw,'requires_gt',False)):
        raise ValueError('Unexpected architecture or supervision')
    ck=torch.load(str(args.weights),map_location='cpu',mmap=True,weights_only=False)
    state=ck['ema']['module']
    if ck['completed_epochs']!=87 or ck['epoch']!=86 or ck['cache_mode']!='shared_evidence':
        raise ValueError('Expected original shared G5 epoch 87 EMA')
    raw.load_state_dict(state,strict=True)
    if len(state)!=1284 or not all(torch.equal(v,state[k]) for k,v in raw.state_dict().items()):
        raise ValueError('Source EMA did not load exactly')
    del state,ck
    models,scopes=make_paired_models(raw.float())
    for a in ('ramp','mixed'):
        models[a]=copy.deepcopy(models['wide'])
        scopes[a]=copy.deepcopy(scopes['wide'])
    for scope in scopes.values():
        scope.update(evidence_spec('wide'))
    for a in ARMS:
        if scopes[a]!=scopes['control'] or (scopes[a]['decoder_parameters'],scopes[a]['g5_parameters'])!=(8045086,177670):
            raise ValueError('Invalid trainable scope')
        copied=models[a].state_dict()
        if not all(torch.equal(v,copied[k]) for k,v in raw.state_dict().items()):
            raise ValueError('Unpaired start')
    meta=dict(checkpoint=str(args.weights),component='ema.module',completed_epochs=87,
              arms=LABEL,training='W1 matched AdamW, fixed or phased admission')
    return cfg,models,scopes,meta

def delta(a,b):
    return [100*(u-v) for u,v in zip(a,b)]

def contrasts(rows,initial):
    result={}
    for tag in LABEL.values():
        on,off=tag+'_on',tag+'_off'
        result[tag]=dict(rank=delta(rows[on],rows[off]),adapt_off=delta(rows[off],initial[off]),
                         adapt_on=delta(rows[on],initial[on]))
        result[tag]['vs_N']=delta(rows[on],rows['N_on'])
        result[tag]['vs_S']=delta(rows[on],rows['S_on'])
        result[tag]['vs_M']=delta(rows[on],rows['M_on'])
    return result

def run(args):
    dist_utils.setup_distributed(seed=0)
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    if dist_utils.get_world_size()!=8:
        raise RuntimeError('Expected one eight-GPU node')
    root=args.output
    probe=args.phase=='preflight'
    main=dist_utils.is_main_process()
    if main and probe:
        root.mkdir(exist_ok=False)
    torch.distributed.barrier()
    def record(name,obj):
        if main:write_json(root/(name+'.json'),obj)
    def status(stage,**kw):
        row=dict(stage=stage,phase=args.phase,**kw)
        record('status',row)
        if main:print(json.dumps(row),flush=True)

    cfg,models,scopes,meta=load_pair(args)
    if not probe:
        prior=json.loads((root/'preflight.json').read_text())
        if not prior['passed'] or prior['sources']!=meta or (root/'settings.json').exists():
            raise RuntimeError('Require independent successful preflight')
    frozen={k:snapshot_frozen_state(m) for k,m in models.items()}
    criteria={a:copy.deepcopy(cfg.criterion) for a in ARMS}
    optimizers,scalers,parallel,ctx={},{},{},{}
    success={a:0 for a in ARMS}
    for a,m in models.items():
        m.to(device)
        c=criteria[a].to(device)
        c.register_forward_pre_hook(criterion_fp32_inputs,with_kwargs=True)
        guard_raw_losses(getattr(c,'base_criterion',c))
        opt=make_optimizer(m,cfg.yaml_cfg['optimizer'],5e-6,5e-5)
        scaler=copy.deepcopy(cfg.scaler)
        if opt.state or scaler.get_scale()!=256.:
            raise RuntimeError('Expected fresh AdamW and AMP scale 256')
        def mark(_opt,_args,_kwargs,key=a):
            success[key]+=1
        opt.register_step_post_hook(mark)
        optimizers[a],scalers[a]=opt,scaler
        ctx[a]=AdmissionTraining(m,device)
    if not probe:
        val=dist_utils.warp_loader(cfg.val_dataloader,shuffle=False)

    @torch.no_grad()
    def evaluate_point(step):
        rng=capture_torch_rng()
        cases={}
        for a,m in models.items():
            if step==0 and a!='control':
                for mode in ('off','on'):
                    cases[LABEL[a]+'_'+mode]=cases['N_'+mode]
                continue
            m.eval()
            crit=criteria[a].eval()
            for mode in ('off','on'):
                key=LABEL[a]+'_'+mode
                status('evaluation',step=step,case=key)
                with ExitStack() as stack:
                    stack.enter_context(m.register_forward_pre_hook(verify_images,with_kwargs=True))
                    stack.enter_context(level_c_with_admission(m,admission_prior='W1'))
                    stack.enter_context(m.frontend.register_forward_hook(verify_members))
                    if mode=='on':stack.enter_context(claim_rank(m))
                    row=evaluate_model(cfg,m,crit,val,device,DATA_EPOCH)
                v=row['metrics12']
                if row['unique_evaluated_images']!=548:raise RuntimeError('Missing images')
                cases[key]=v
                record(f'step_{step}_{key}',dict(metrics12=v,images=548,query_count=300,case=key,
                    execution=row['execution']))
            set_training_mode(m)
            crit.train()
            check_frozen_state(m,frozen[a])
        restore_torch_rng(rng)
        return cases

    if not probe:
        initial=evaluate_point(0)
        record('initial',dict(metrics12=initial,one_eval_per_identical_state=True,sources=meta))
    for a,m in models.items():
        set_training_mode(m)
        criteria[a].train()
        parallel[a]=dist_utils.warp_model(m,sync_bn=False,find_unused_parameters=True)
    loader=dist_utils.warp_loader(cfg.train_dataloader,shuffle=True)
    if (len(loader.dataset),len(loader),loader.batch_size,loader.collate_fn.stop_epoch,
            loader.collate_fn.base_size)!=(6471,BATCHES_PER_EPOCH,2,72,640):
        raise ValueError('Unexpected data protocol')
    if not probe:
        record('settings',dict(initialization=meta,arms=LABEL,seed=0,source=str(ROOT),config=str(args.config),
            optimizer='fresh AdamW',groups=[(g['component'],g['lr'],g['weight_decay'],len(g['params']))
              for g in optimizers['control'].param_groups],scaler=scalers['control'].state_dict(),
            preflight_discarded=True,data_epoch=DATA_EPOCH,steps=STEPS,global_batch=16,
            train_scope=scopes['control'],policy='N native, S always W1, G linear ramp, M half each batch. All eval W1 admission and prior, on adds claim rank',
            component='model',new_ema=False,images_only_eval=True,backend_eval='FP32, same as 25168',
            backend_train='AMP no TF32, cuDNN benchmark',prior=ctx['control'].w.tolist(),
            rank_weight=load_claim_rank('cpu').tolist()))
    loader.generator=torch.Generator().manual_seed(dist_utils.get_rank())
    dist_utils.setup_seed(0)
    loader.set_epoch(DATA_EPOCH)
    loader.sampler.set_epoch(DATA_EPOCH)
    skipped=0
    start=time.monotonic()
    probe_rows,history=[],{}
    status('training',step=0)
    for batch,(images,targets) in enumerate(loader):
        step=batch+1
        if tuple(images.shape)!=(2,3,640,640):raise ValueError('Expected 2 images per GPU')
        images=images.to(device)
        targets=[{k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in t.items()} for t in targets]
        before=dict(success)
        with torch.backends.cudnn.flags(enabled=True,benchmark=True,deterministic=False,allow_tf32=False), ExitStack() as stack:
            for a in ARMS:
                scheduled=(0 if batch==0 else 403) if probe else batch
                ctx[a].take=exposure(a,scheduled,dist_utils.get_rank())
                stack.enter_context(ctx[a])
            rows,stepped=train_batch(models,parallel,criteria,optimizers,scalers,images,targets,
                                    DATA_EPOCH,batch,inspect_gradients=probe)
        if any(ctx[a].calls!=step or success[a]!=before[a]+int(stepped) for a in ARMS):
            raise RuntimeError('Missing C handoff or optimizer update')
        skipped+=int(not stepped)
        if probe:
            if not stepped:raise RuntimeError('Preflight update skipped')
            probe_rows.append(rows)
        if step%50==0:status('training',step=step,updates=success,skips=skipped,seconds=time.monotonic()-start)
        if step not in ((2,) if probe else STEPS):continue
        for a in ARMS:check_frozen_state(models[a],frozen[a])
        reports=dist_utils.all_gather(dict(rank=dist_utils.get_rank(),steps=step,updates=success.copy(),
            skipped=skipped,changed_members={LABEL[a]:ctx[a].count for a in ARMS},images=2*step,
            exposed={LABEL[a]:ctx[a].exposed for a in ARMS},frozen_exact=True,batches=probe_rows))
        if len(reports)!=8 or any(r['updates']!=success or r['changed_members']['N']!=0 for r in reports):
            raise RuntimeError('Rank divergence or changed native control')
        for a in ARMS:
            total=sum(r['exposed'][LABEL[a]] for r in reports)
            batches=[0,403] if probe else range(step)
            expected=sum(sum(exposure(a,b,rank)) for rank in range(8) for b in batches)
            if total!=expected or (total and not sum(r['changed_members'][LABEL[a]] for r in reports)):
                raise RuntimeError('Incorrect scheduling or inactive intervention')
        if probe:
            record('preflight',dict(passed=True,sources=meta,ranks=reports,discarded=True))
            break
        cases=evaluate_point(step)
        comparison=dict(step=step,metrics12=cases,delta_points=contrasts(cases,initial),ranks=reports)
        history[step]=comparison
        if main:
            for a,m in models.items():
                tag=LABEL[a]
                torch.save(dict(model=m.state_dict(),optimizer=optimizers[a].state_dict(),
                    scaler=scalers[a].state_dict(),training_policy=tag,training_scope=scopes[a],
                    source_checkpoint=meta['checkpoint'],source_component='ema.module',component='model',step=step,data_epoch=DATA_EPOCH,
                    updates=success[a],skipped=skipped,metrics12={k:v for k,v in cases.items() if k.startswith(tag)}),
                    root/f'{tag}_{step}.pth')
        record(f'comparison_step_{step}',comparison)
        torch.distributed.barrier()
    if not probe:
        if set(history)!=set(STEPS):raise RuntimeError('Missing measurements')
        record('final_comparison',dict(initial=initial,history=history,preflight_discarded=True))
    status('complete',step=step,updates=success,skips=skipped)
    dist_utils.cleanup()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('config','weights','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--phase',choices=['preflight','train'],required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():os._exit(1)
        raise
