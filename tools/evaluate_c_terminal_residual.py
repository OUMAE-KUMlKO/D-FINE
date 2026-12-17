"""Frozen C: estimate terminal edge errors and isolate reference timing."""
import argparse
import os
from pathlib import Path
import sys
import traceback

import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.misc import dist_utils
from src.zoo.dfine.utils import inverse_sigmoid
from tools.c_qualified_missed_ranking import _iou
from tools.evaluate_c_reference_gate import fit
from tools.evaluate_c_native_anchor_pair import evaluate_model
from tools.evaluate_c_reranking_strength import build_model, write_json
from tools.train_c_local_selection_gradient_pair import model_forward
from tools.train_g5_cache_adaptation_pair import snapshot_frozen_state, check_frozen_state

SOURCES=('c','pooled','fine')


def edge_coords(boxes):
    x,y,w,h=boxes.unbind(-1)
    return torch.stack((x-w/2,x+w/2,y-h/2,y+h/2),-1)*640


def reference_shift(old, pixels):
    base=old.sigmoid()
    limit=(base[...,2:]*.5-1e-6).clamp(0,4/640).repeat_interleave(2,-1)
    l,r,t,b=torch.maximum(-limit,torch.minimum(limit,pixels/640)).unbind(-1)
    desired=base+torch.stack(((l+r)/2,(t+b)/2,r-l,b-t),-1)
    return old+(torch.logit(desired.clamp(1e-6,1-1e-6))-torch.logit(base.clamp(1e-6,1-1e-6)))


def sample_sides(feature,grid,valid,pooled):
    if pooled:
        feature=F.avg_pool2d(feature,2,2)
    raw=F.grid_sample(feature,grid*2-1,mode='bilinear',padding_mode='zeros',align_corners=False)
    raw=raw.permute(0,2,3,1).reshape(*valid.shape,feature.shape[1])
    return ((raw*valid[...,None]).sum(3)/valid.sum(3).clamp_min(1)[...,None]).flatten(3)


def solve_sides(acc):
    pairs=[fit(a) for a in acc]
    return tuple(torch.stack(v) for v in zip(*pairs))


def predict(x,reg):
    return (x*reg[0]).sum(-1)+reg[1]


class TerminalContext:
    def __init__(self,model):
        self.front=model.frontend
        self.stage=model.backbone.stages[0]
        self.pre=model.decoder.pre_bbox_head
        self.mode='off'
        self.reg={}
        self.feature=None

    def capture(self,module,args,output):
        self.feature=output.detach()

    def initialize(self,module,args,output):
        self.orig=self.result=output
        self.pre_calls=0
        self.bias=None
        if self.mode=='off':
            return
        pool=output['pool']
        self.x={'c':pool['selected_boundary_evidence'].flatten(3)}
        source=self.mode.split('_')[0]
        if source!='c':
            if self.feature is None or self.feature.shape[1]!=128:
                raise RuntimeError('Missing stage0')
            orig=output['boxes_unact'].sigmoid()
            grid,valid=module._boundary_grid(orig,(640,640))
            for name in ('pooled','fine'):
                if self.mode=='observe' or source==name:
                    side=sample_sides(self.feature,grid,valid,name=='pooled')
                    self.x[name]=torch.cat([self.x['c'],side],-1)
        if self.mode=='observe':
            return
        raw=output['boxes_unact']
        self.shifted=reference_shift(raw,predict(self.x[source],self.reg[source]))
        if self.mode.endswith('_early'):
            self.result=dict(output,boxes_unact=self.shifted)
            return self.result
        if not self.mode.endswith('_split'):
            raise ValueError(self.mode)
        self.bias=inverse_sigmoid(self.shifted.sigmoid())-inverse_sigmoid(raw.sigmoid())

    def decode(self,module,args,output):
        self.pre_calls+=1
        self.pre_input=args[0].detach()
        if self.bias is not None:
            if output.shape!=self.bias.shape:
                raise RuntimeError('Expected 300 ordinary queries only')
            return output+self.bias

    def __enter__(self):
        self.handles=[self.stage.register_forward_hook(self.capture),
                      self.front.register_forward_hook(self.initialize,prepend=True),
                      self.pre.register_forward_hook(self.decode)]
        return self

    def __exit__(self,*args):
        for handle in self.handles:
            handle.remove()


def residual_targets(out,targets,criterion):
    predictions={k:out[k] for k in ('pred_boxes','pred_logits')}
    indices=criterion.matcher(predictions,targets)['indices']
    use=torch.zeros_like(out['pred_boxes'][...,0],dtype=torch.bool)
    labels=torch.zeros_like(out['pred_boxes'])
    for i,(q,g) in enumerate(indices):
        truth=targets[i]['boxes'][g]
        boxes=out['pred_boxes'][i,q]
        use[i,q]=_iou(boxes,truth).diag()>=.5
        labels[i,q]=(edge_coords(truth)-edge_coords(boxes)).clamp(-4,4)
    return use,labels[use]


def calibrate(cfg,model,criterion,ctx,device):
    loader=dist_utils.warp_loader(cfg.train_dataloader,shuffle=True)
    rank=dist_utils.get_rank()
    loader.generator=torch.Generator().manual_seed(rank)
    loader.sampler.seed=0
    loader.set_epoch(85)
    loader.sampler.set_epoch(85)
    dist_utils.setup_seed(rank)
    if len(loader)!=404 or loader.batch_size!=2:
        raise RuntimeError('Expected epoch85 batch16')
    iterator=iter(loader)
    acc={}
    stats=torch.zeros(len(SOURCES),7,device=device,dtype=torch.float64)
    ids=[]
    ctx.mode='observe'
    for step in range(96):
        images,targets=next(iterator)
        ids.extend(int(t['image_id']) for t in targets)
        if images.shape[-2:]!=(640,640):
            raise RuntimeError('Require fixed 640 input')
        targets=[{k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in t.items()} for t in targets]
        out,_=model_forward(model,images.to(device),step==0)
        if step==0 and (ctx.feature.shape[-2:]!=(160,160) or torch.equal(ctx.x['pooled'],ctx.x['fine'])):
            raise RuntimeError('Distinct stage0 features required')
        valid,y=residual_targets(out,targets,criterion)
        for j,key in enumerate(SOURCES):
            x=ctx.x[key][valid]
            if step<64:
                z=torch.cat([x,y[...,None],torch.ones_like(y[...,None])],-1).double().transpose(0,1)
                gram=z.transpose(1,2)@z
                if key not in acc:
                    acc[key]=gram
                else:
                    acc[key]+=gram
                if step==63:
                    torch.distributed.all_reduce(acc[key])
                    ctx.reg[key]=solve_sides(acc[key])
                    if not all(torch.isfinite(v).all() for v in ctx.reg[key]):
                        raise RuntimeError('Nonfinite terminal calibration')
            else:
                pred=predict(x,ctx.reg[key]).clamp(-4,4)
                stats[j]+=torch.stack([y.new_tensor(y.numel()), y.abs().sum(),(y-pred).abs().sum(),
                                       y.square().sum(),(y-pred).square().sum(),pred.abs().sum(),
                                       ((y*pred)>0).sum()])
    torch.distributed.all_reduce(stats)
    trace=dist_utils.all_gather(ids)
    train={i for v in trace for i in v[:128]}
    test={i for v in trace for i in v[128:]}
    if train&test or len(train)!=1024 or len(test)!=512:
        raise RuntimeError('Require disjoint calibration and holdout')
    report={}
    for key,(n,ab,ae,sq,err,d,positive) in zip(SOURCES,stats.tolist()):
        report[key]=dict(fit_matches=int(acc[key][0,-1,-1]),holdout_matches=int(n/4),
                         features_per_side=ctx.reg[key][0].shape[1],mae_before=ab/n,mae_after=ae/n,
                         mean_abs_correction=d/n,relative_mse_reduction=1-err/sq,same_sign=positive/n)
    return report


def verify(model,ctx,val,device):
    images=next(iter(val))[0].to(device)
    ctx.mode='off'
    base,_=model_forward(model,images,True)
    original_input=ctx.pre_input
    pool=ctx.orig['pool']
    motion={}
    for source in SOURCES:
        for path in ('early','split'):
            ctx.mode=source+'_'+path
            output,_=model_forward(model,images,True)
            if (ctx.pre_calls!=1 or ctx.orig['pool'] is not ctx.result['pool']
                    or ctx.result['content'] is not ctx.orig['content']
                    or any(not torch.equal(ctx.orig['pool'][k],pool[k]) for k in
                           ('selected_local','ids','selected_boundary_evidence','logits'))):
                raise RuntimeError('Original C selection or Q inputs changed')
            if path=='early':
                shifted=ctx.shifted
                delta=(edge_coords(shifted.sigmoid())-edge_coords(ctx.orig['boxes_unact'].sigmoid())).abs()
                if not (delta.max()<=4.001 and delta.mean()>0):
                    raise RuntimeError('Invalid reference movement')
                motion[source]=float(delta.mean())
            elif not torch.equal(ctx.pre_input,original_input) or not torch.equal(shifted,ctx.shifted):
                raise RuntimeError('Split path must keep the original pre-head input and same new reference')
            if torch.equal(base['pred_boxes'],output['pred_boxes']):
                raise RuntimeError('No actual movement')
    ctx.mode='off'
    restored,_=model_forward(model,images,True)
    if any(not torch.equal(base[k],restored[k]) for k in ('pred_boxes','pred_logits')):
        raise RuntimeError('Restoring original path changed predictions')
    return motion


@torch.no_grad()
def run(args):
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size()!=8:
        raise ValueError('Expected eight GPUs')
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    cfg,model,meta=build_model(args)
    model.to(device).eval()
    criterion=cfg.criterion.to(device).eval()
    if (meta['epoch']!=85 or round(meta['expected_metrics'][0]*100,6)!=30.354534
            or criterion.weight_dict.get('loss_ddf',0.) or any(p.requires_grad for p in model.parameters())):
        raise RuntimeError('Expected frozen epoch86 EMA and DDF disabled')
    frozen=snapshot_frozen_state(model)
    val=dist_utils.warp_loader(cfg.val_dataloader,shuffle=False)
    out=args.output
    if dist_utils.is_main_process():
        out.mkdir(exist_ok=False)
        write_json(out/'settings.json',dict(meta,fit_images=1024,holdout_images=512,
            target='GT minus terminal edges, Hungarian matched IoU>=.5, clipped at 4px',
            input_size=640,ridge=.01,paths=['early','split'],sources=list(SOURCES)))
    results={}
    with TerminalContext(model) as ctx:
        calibration=calibrate(cfg,model,criterion,ctx,device)
        if dist_utils.is_main_process():
            write_json(out/'calibration.json',calibration)
            torch.save({s:tuple(t.cpu() for t in reg) for s,reg in ctx.reg.items()},out/'readouts.pth')
        checks=dist_utils.all_gather(verify(model,ctx,val,device))
        for mode in ['off']+[s+'_'+k for s in SOURCES for k in ('early','split')]:
            ctx.mode=mode
            case=evaluate_model(cfg,model,criterion,val,device,85)
            if mode=='off' and case['metrics12']!=meta['expected_metrics']:
                raise RuntimeError('Source 12 metrics mismatch')
            delta=[100*(x-y) for x,y in zip(case['metrics12'],meta['expected_metrics'])]
            results[mode]=dict(metrics12=case['metrics12'],delta_points=delta,
                                images=case['unique_evaluated_images'],execution=case['execution'])
            if dist_utils.is_main_process():
                write_json(out/f'{mode}.json',results[mode])
        check_frozen_state(model,frozen)
    torch.distributed.barrier()
    if dist_utils.is_main_process():
        write_json(out/'report.json',dict(cases=results,calibration=calibration,
            frozen_state_exact=True,off_exact=True,first_batch_reference_motion_by_rank=checks))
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
