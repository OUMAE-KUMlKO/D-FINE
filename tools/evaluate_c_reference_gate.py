"""Fit a C-only reference decision on train images and replay it in the frozen detector."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.misc import dist_utils
from tools.c_coarse_boundary_geometry import CoarseBoundaryGeometryHead, CoarseBoundaryGeometryContext
from tools.c_qualified_missed_ranking import _iou
from tools.diagnose_c_coarse_geometry_transfer import distributed_padding_mask
from tools.evaluate_c_reranking_strength import RecordingLoader, build_model, write_json
from tools.evaluate_c_native_anchor_pair import evaluate_model
from tools.train_c_local_selection_gradient_pair import model_forward
from tools.train_g5_cache_adaptation_pair import snapshot_frozen_state, check_frozen_state

BASE=Path('/cluster/home/zzy/D-FINE/output')
GEOM=BASE/'c_coarse_boundary_geometry_20261217/results'
CACHE=BASE/'c_coarse_geometry_transfer_retry_20261217/results/records.pt'
RIDGE=.01


def moments(x,y):
    z=torch.cat([x, y[:,None],torch.ones_like(y[:,None])],1).double()
    return z.T @ z


def fit(acc):
    a=acc/acc[-1,-1]
    mu=a[:-1,-1]
    cov=a[:-1,:-1]-mu[:,None]*mu[None]
    std=cov.diag()[:-1].clamp_min(1e-10).sqrt()
    corr=cov[:-1,:-1]/(std[:,None]*std[None])
    corr.diagonal().add_(RIDGE)
    beta=torch.linalg.solve(corr,cov[:-1,-1]/std)/std
    return beta.float(),(mu[-1]-mu[:-1]@beta).float()


def score(x,reg):
    return x@reg[0]+reg[1]


def swap(mask,boxes):
    order=boxes[...,2:].prod(-1).argsort(dim=1,stable=True)
    return mask.gather(1,order.gather(1,order.argsort(dim=1)^1))


def utility(old,new,truth):
    if not len(truth):
        return torch.zeros(len(old),dtype=torch.bool,device=old.device),old.new_zeros(len(old))
    before,idx=_iou(old,truth).max(1)
    after=_iou(new,truth).gather(1,idx[:,None]).squeeze(1)
    return before>=.5,after-before


class Gate(CoarseBoundaryGeometryContext):
    def __init__(self,model,head):
        super().__init__(model,head)
        self.targets=self.reg=self.cache=None
        self.begin('off')

    def begin(self,mode):
        self.mode=mode
        self.enabled=mode!='off'
        self.batch=-1
        self.rows={}

    def _modify_geometry(self,module,args,output):
        super()._modify_geometry(module,args,output)
        if not self.enabled:
            return
        pool=self.original_pool
        selected=pool['selected_local']
        def take(value):
            return value.gather(1,selected[...,None].expand(-1,-1,value.size(-1)))
        box=take(pool['boxes'])
        delta=take(self.geometry['actual_delta_pixels'])
        raw=pool['selected_boundary_evidence'].flatten(3)
        self.x=torch.cat([raw.flatten(2),(raw*delta[...,None]).flatten(2),
                          take(pool['base_logits']).sigmoid(),take(pool['logits']).sigmoid(),
                          box[...,2:].clamp_min(1e-6).log(),delta,delta.abs()],-1)
        mask=torch.ones_like(selected,dtype=torch.bool)
        if self.mode in ('learned','swapped'):
            mask=score(self.x,self.reg)>0
            if self.mode=='swapped':
                mask=swap(mask,box)
        if self.targets is not None:
            self.batch+=1
            padding=distributed_padding_mask(dist_utils.get_rank(),self.batch,4,8,548,len(self.targets))
            for j,target in enumerate(self.targets):
                if padding[j]:
                    continue
                key=int(target['image_id'])
                if self.mode=='gt_assisted':
                    a=self.cache[key]
                    if (not torch.equal(a['selected_local'],selected[j].cpu())
                            or not torch.equal(a['pool_ids'],pool['ids'][j].cpu())
                            or not torch.equal(a['coarse_boxes_original'],pool['boxes'][j].cpu())
                            or not torch.equal(a['coarse_boxes_geometry'],self.geometry['boxes'][j].cpu())):
                        raise RuntimeError('24965 cache mismatch')
                    valid,y=utility(a['final']['original']['pred_boxes'],a['final']['geometry']['pred_boxes'],a['gt_boxes'])
                    mask[j]=(valid & (y>0)).to(mask.device)
                self.rows[key]=int(mask[j].sum())
        self.pool=pool
        self.output=dict(output,boxes_unact=torch.where(mask[...,None],self.output['boxes_unact'],output['boxes_unact']))
        return self.output


@torch.no_grad()
def calibrate(cfg,model,ctx,device):
    loader=dist_utils.warp_loader(cfg.train_dataloader,shuffle=True)
    rank=dist_utils.get_rank()
    loader.generator=torch.Generator().manual_seed(rank)
    loader.sampler.seed=0
    loader.set_epoch(85)
    loader.sampler.set_epoch(85)
    dist_utils.setup_seed(rank)
    if len(loader)!=404 or loader.batch_size!=2:
        raise RuntimeError('Expected seed0 epoch85 batch16')
    iterator=iter(loader)
    acc=None
    stats=torch.zeros(7,device=device,dtype=torch.float64)
    ids=[]
    for step in range(96):
        images,targets=next(iterator)
        images=images.to(device)
        ids.extend(int(t['image_id']) for t in targets)
        ctx.begin('off')
        old,_=model_forward(model,images,step==0)
        orig=ctx.original_output
        ctx.begin('full')
        new,_=model_forward(model,images,step==0)
        if any(not torch.equal(orig['pool'][k],ctx.pool[k]) for k in ('selected_local','ids','selected_boundary_evidence')):
            raise RuntimeError('Calibration pairs changed C inputs')
        data=[utility(a,b,t['boxes'].to(device)) for a,b,t in zip(old['pred_boxes'],new['pred_boxes'],targets)]
        valid,y=[torch.stack(v) for v in zip(*data)]
        x,y=ctx.x[valid],y[valid]
        if step<64:
            batch=moments(x,y)
            acc=batch if acc is None else acc+batch
            if step==63:
                torch.distributed.all_reduce(acc)
                ctx.reg=fit(acc)
                if not all(torch.isfinite(v).all() for v in ctx.reg):
                    raise RuntimeError('Nonfinite calibration')
        else:
            estimate=score(x,ctx.reg)
            active=estimate>0
            stats+=torch.stack([y.new_tensor(len(y)),active.sum(),y.sum(),y[active].sum(),
                                y.clamp_min(0).sum(),(active==(y>0)).sum(),(y>0).sum()]).double()
    torch.distributed.all_reduce(stats)
    seen=dist_utils.all_gather(ids)
    train_ids={n for r in seen for n in r[:128]}
    test_ids={n for r in seen for n in r[128:]}
    if train_ids & test_ids or len(train_ids)!=1024 or len(test_ids)!=512:
        raise RuntimeError('Unexpected calibration/holdout image split')
    n,k,all_gain,active_gain,positive_gain,correct,positive=stats.tolist()
    return dict(fit_images=len(train_ids),holdout_images=len(test_ids),fit_samples=int(acc[-1,-1]),
                feature_dim=len(ctx.reg[0]),holdout_samples=int(n),positive_fraction=positive/n,
                enabled_fraction=k/n,sign_accuracy=correct/n,all_mean_delta=all_gain/n,
                enabled_contribution_per_sample=active_gain/n,gt_positive_contribution_per_sample=positive_gain/n)


@torch.no_grad()
def run(args):
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size()!=8:
        raise ValueError('Expected eight GPUs')
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    cfg,model,meta=build_model(args)
    payload=torch.load(GEOM/'geometry_step_200.pth',map_location='cpu',weights_only=False)
    if (meta['epoch']!=85 or payload['initialization']['expected_metrics']!=meta['expected_metrics']
            or payload['step']!=200 or not payload['original_detector_frozen']):
        raise ValueError('Require 24963 head and original source')
    head=CoarseBoundaryGeometryHead()
    head.load_state_dict(payload['head'],strict=True)
    head.to(device).requires_grad_(False).eval()
    model.to(device).eval()
    criterion=cfg.criterion.to(device).eval()
    if criterion.weight_dict.get('loss_ddf',0.):
        raise RuntimeError('DDF must stay off')
    val=dist_utils.warp_loader(cfg.val_dataloader,shuffle=False)
    out=args.output
    if dist_utils.is_main_process():
        out.mkdir(exist_ok=False)
        write_json(out/'settings.json',dict(meta,head=str(GEOM/'geometry_step_200.pth'),
                   cache=str(CACHE),ridge=RIDGE,train_batches=64,holdout_batches=32))
    results={}
    with Gate(model,head) as ctx:
        frozen=snapshot_frozen_state(model)
        calibration=calibrate(cfg,model,ctx,device)
        if dist_utils.is_main_process():
            write_json(out/'calibration.json',calibration)
            torch.save(dict(weight=ctx.reg[0].cpu(),bias=ctx.reg[1].cpu()),out/'gate.pth')
        full=json.loads((GEOM/'comparison_step_200.json').read_text())['geometry_on']['metrics12']
        for mode in ('off','full','learned','swapped','gt_assisted'):
            ctx.begin(mode)
            if mode=='gt_assisted':
                ctx.cache=torch.load(CACHE,map_location='cpu',weights_only=False)['images']
            result=evaluate_model(cfg,model,criterion,RecordingLoader(val,ctx),device,85)
            expected={'off':meta['expected_metrics'],'full':full}.get(mode)
            if expected is not None and result['metrics12']!=expected:
                raise RuntimeError(f'Endpoint mismatch: {mode}')
            if mode!='off':
                rows=[item for shard in dist_utils.all_gather(ctx.rows) for item in shard.items()]
                if len(rows)!=548 or len(dict(rows))!=548:
                    raise RuntimeError('Expected 548 unique image decisions')
                if mode=='learned':
                    learned=dict(rows)
                elif mode=='swapped' and learned!=dict(rows):
                    raise RuntimeError('Per-image gate counts differ')
                result['enabled_count']=sum(v for _,v in rows)
                if mode=='gt_assisted' and result['enabled_count']!=38582:
                    raise RuntimeError('Unexpected retrospective gate count')
            result.update(gt_assisted=mode=='gt_assisted',coverage_uses_original_pool=True,
                delta_points=[100*(x-y) for x,y in zip(result['metrics12'],meta['expected_metrics'])])
            results[mode]=result
            if dist_utils.is_main_process():
                write_json(out/f'{mode}.json',result)
        check_frozen_state(model,frozen)
    torch.distributed.barrier()
    if dist_utils.is_main_process():
        write_json(out/'report.json',dict(cases=results,calibration=calibration,
            frozen_state_exact=True,endpoints_exact=True,per_image_budget_exact=True))
    dist_utils.cleanup()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','reference','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
