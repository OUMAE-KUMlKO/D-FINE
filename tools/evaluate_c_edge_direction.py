"""Compare polarity-independent edge direction with its magnitude, using fixed C selection."""
import argparse
import os
from pathlib import Path
import sys
import traceback

import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.evaluate_c_terminal_residual import (
    TerminalContext, inverse_sigmoid, reference_shift, predict, solve_sides, residual_targets,
    dist_utils, model_forward, build_model, evaluate_model, snapshot_frozen_state, check_frozen_state,
    write_json,
)

ARMS=('magnitude','signed')
DIAGNOSTIC=('terminal_linear','terminal_signed')


def direction_pair(x,valid):
    inner,mid,outer=x.unbind(-2)
    di,do=(mid-inner).square(),(mid-outer).square()
    r=(do-di)/(do+di+1e-6)
    keep=valid.all(-1)[...,None]
    contributions=r*keep/keep.sum(-2,keepdim=True).clamp_min(1)
    return contributions.abs().sum(-2),contributions.sum(-2)


def sample(front,feature,boxes):
    grid,valid=front._boundary_grid(boxes,(640,640))
    x=F.grid_sample(feature,grid*2-1,align_corners=False,mode='bilinear',padding_mode='zeros')
    x=x.permute(0,2,3,1).reshape(*valid.shape,feature.shape[1])
    return x,valid


class DirectionContext(TerminalContext):
    def initialize(self,module,args,output):
        self.orig=self.result=output
        self.pre_calls=0
        self.bias=None
        if self.mode=='off':
            return
        raw=output['boxes_unact']
        self.c=output['pool']['selected_boundary_evidence'].flatten(3)
        x,valid=sample(module,self.feature,raw.sigmoid())
        mag,signed=direction_pair(x,valid)
        self.x={k:torch.cat((self.c,v),-1) for k,v in zip(ARMS,(mag,signed))}
        if self.mode=='observe':
            return
        shifted=reference_shift(raw,predict(self.x[self.mode],self.reg[self.mode]))
        self.bias=inverse_sigmoid(shifted.sigmoid())-inverse_sigmoid(raw.sigmoid())

    def diagnostic_features(self,final):
        if self.mode!='observe':
            raise RuntimeError('Terminal samples are diagnostic only')
        x,valid=sample(self.front,self.feature,final)
        linear=((x*valid[...,None]).sum(3)/valid.sum(3).clamp_min(1)[...,None]).flatten(3)
        self.x['terminal_linear']=torch.cat((self.c,linear),-1)
        self.x['terminal_signed']=torch.cat((self.c,direction_pair(x,valid)[1]),-1)


def calibrate(cfg,model,criterion,ctx,device):
    loader=dist_utils.warp_loader(cfg.train_dataloader,shuffle=True)
    rank=dist_utils.get_rank()
    loader.generator=torch.Generator().manual_seed(rank)
    loader.sampler.seed=0
    loader.set_epoch(85)
    loader.sampler.set_epoch(85)
    dist_utils.setup_seed(rank)
    iterator=iter(loader)
    ctx.mode='observe'
    keys=ARMS+DIAGNOSTIC
    acc={}
    stats=torch.zeros(len(keys),6,device=device,dtype=torch.float64)
    ids=[]
    for step in range(96):
        images,targets=next(iterator)
        ids.extend(int(t['image_id']) for t in targets)
        targets=[{k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in t.items()} for t in targets]
        out,_=model_forward(model,images.to(device),step==0)
        ctx.diagnostic_features(out['pred_boxes'])
        valid,y=residual_targets(out,targets,criterion)
        if step==0 and torch.equal(ctx.x['magnitude'],ctx.x['signed']):
            raise RuntimeError('Direction inputs coincide')
        for j,key in enumerate(keys):
            x=ctx.x[key][valid]
            if step<64:
                z=torch.cat((x,y[...,None],torch.ones_like(y[...,None])),-1).double().transpose(0,1)
                gram=z.transpose(1,2)@z
                if key not in acc:
                    acc[key]=gram
                else:
                    acc[key]+=gram
                if step==63:
                    torch.distributed.all_reduce(acc[key])
                    ctx.reg[key]=solve_sides(acc[key])
            else:
                pred=predict(x,ctx.reg[key]).clamp(-4,4)
                stats[j]+=torch.stack([y.new_tensor(y.numel()),y.abs().sum(),(y-pred).abs().sum(),
                                       y.square().sum(),(y-pred).square().sum(),((y*pred)>0).sum()])
    torch.distributed.all_reduce(stats)
    trace=dist_utils.all_gather(ids)
    if len({i for v in trace for i in v})!=1536 or not torch.isfinite(stats).all():
        raise RuntimeError('Unexpected split or nonfinite statistics')
    summary={}
    for k,(n,ab,ae,sq,err,pos) in zip(keys,stats.tolist()):
        if int(acc[k][0,-1,-1])!=45592 or n!=22395*4:
            raise RuntimeError('25020 original assignment count changed')
        summary[k]=dict(mae_before=ab/n,mae_after=ae/n,relative_mse_reduction=1-err/sq,
                        same_sign=pos/n,terminal_coordinates=k in DIAGNOSTIC)
    for k in DIAGNOSTIC:
        del ctx.reg[k]
    return summary


@torch.no_grad()
def run(args):
    dist_utils.setup_distributed(seed=0)
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    cfg,model,meta=build_model(args)
    model.to(device).eval()
    criterion=cfg.criterion.to(device).eval()
    if (dist_utils.get_world_size()!=8 or meta['epoch']!=85 or criterion.weight_dict.get('loss_ddf',0.)
            or round(meta['expected_metrics'][0]*100,6)!=30.354534):
        raise RuntimeError('Expected eight-GPU epoch86 source')
    frozen=snapshot_frozen_state(model)
    val=dist_utils.warp_loader(cfg.val_dataloader,shuffle=False)
    out=args.output
    if dist_utils.is_main_process():
        out.mkdir(exist_ok=False)
        write_json(out/'settings.json',dict(meta,fit_images=1024,holdout_images=512,fit_matches=45592,
            holdout_matches=22395,arms=ARMS,diagnostic_only=DIAGNOSTIC,mode='split',ridge=.01))
    results={}
    with DirectionContext(model) as ctx:
        calibration=calibrate(cfg,model,criterion,ctx,device)
        if dist_utils.is_main_process():
            write_json(out/'calibration.json',calibration)
            torch.save({s:tuple(t.cpu() for t in reg) for s,reg in ctx.reg.items()},out/'readouts.pth')
        images=next(iter(val))[0].to(device)
        for mode in ('off',)+ARMS:
            ctx.mode=mode
            pred,_=model_forward(model,images,True)
            if mode=='off':
                first,original=ctx.pre_input,pred['pred_boxes']
            elif (ctx.pre_calls!=1 or not torch.equal(first,ctx.pre_input)
                  or torch.equal(original,pred['pred_boxes']) or ctx.orig is not ctx.result):
                raise RuntimeError('Require original first-layer content and a real geometry change')
            result=evaluate_model(cfg,model,criterion,val,device,85)
            if mode=='off' and result['metrics12']!=meta['expected_metrics']:
                raise RuntimeError('Source 12 metrics differ')
            results[mode]=dict(metrics12=result['metrics12'],images=result['unique_evaluated_images'],
                delta_points=[100*(x-y) for x,y in zip(result['metrics12'],meta['expected_metrics'])])
        check_frozen_state(model,frozen)
    torch.distributed.barrier()
    if dist_utils.is_main_process():
        write_json(out/'report.json',dict(cases=results,calibration=calibration,off_exact=True,
                        frozen_state_exact=True,first_layer_content_exact=True))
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
