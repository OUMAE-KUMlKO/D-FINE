"""Train-only conditional coverage risk for replacement among C competitors."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.evaluate_c_group_backup import (
    Backup, QualifiedSwapContext, RecordingLoader, _iou, dist_utils,
    evaluate_model, build_model, write_json, snapshot_frozen_state, check_frozen_state,
)
from tools.train_c_local_selection_gradient_pair import model_forward

MODES=('static','response')
KEYS=('boxes','base_logits','logits','selected_local','selected_boundary_evidence')


def role_features(pool):
    boxes,native,logits,old,evidence=[pool[k] for k in KEYS]
    n=len(old)
    score,labels=logits.max(1)
    order=score.argsort(descending=True,stable=True)
    if not torch.equal(order[:n],old):
        raise RuntimeError('C order mismatch')
    cls=labels[order]
    base=native[order,cls]
    prob=score[order].sigmoid()
    iou=_iou(boxes[order],boxes[old])
    edges=((cls[:,None]==cls[None,:n])&(base[:,None]<base[None,:n])&(iou>=.5)).tril(-1)
    edges=edges&~edges[:n].any(1)[None,:]
    covered,boss=(edges*prob[None,:n]).max(1)
    chosen=(prob*(1-covered)).argsort(descending=True,stable=True)[:n]
    add=order[chosen[chosen>=n]]
    slot=torch.where(covered[:n]>0)[0]
    owner=boss[slot]
    cnt=F.one_hot(owner,n).float()
    depth=cnt.cumsum(0).gather(1,owner[:,None]).squeeze(1)
    margin=logits[old].topk(2,dim=1).values
    shape=torch.log((boxes[old,2:]*640).clamp_min(.01))
    own=torch.cat([score[old,None],base[:n,None],prob[:n,None],margin[:,:1]-margin[:,1:],
                   shape,torch.arange(n,device=old.device)[:,None]/n],1)
    relation=torch.stack([iou[slot,owner],cnt.sum(0)[owner].log1p(),depth.log1p(),
                          edges[slot].float().sum(1),prob[slot]*(1-covered[slot]),
                          prob[slot]/prob[owner].clamp_min(1e-7)],1)
    a,b=evidence[slot].flatten(2),evidence[owner].flatten(2)
    x=torch.cat([own[slot],own[owner],relation,F.cosine_similarity(a,b,dim=2),
                 (a-b).abs().mean(2),a.abs().mean(2),b.abs().mean(2)],1)
    if len(slot)<len(add):
        raise RuntimeError('Too few overlapping candidates')
    return slot,x,add


def select_risk(old,slots,add,score):
    chosen=slots[score.argsort(stable=True)[:len(add)]].sort().values
    new=old.clone()
    new[chosen]=add
    return new


def budget(out,j,target):
    pred=out['pred_boxes'][j]
    labels=target['labels']
    logits=out['pred_logits'][j]
    k=logits.shape[1]
    top=logits.sigmoid().flatten().topk(300).indices
    q,c=top//k,top%k
    valid=F.one_hot(c,k).cumsum(0).gather(1,c[:,None])<=100
    hit=_iou(pred,target['boxes'])[q]*((c[:,None]==labels)&valid)
    return pred.new_zeros((len(pred),len(labels))).scatter_reduce_(0,q[:,None].expand_as(hit),hit,reduce='amax')


def targets_after(old,new,dropped):
    old_hits=old[dropped]
    if not old.shape[1]:
        return (old_hits.new_zeros(len(old_hits)),)*2
    thresholds=torch.arange(10,device=old.device)*.05+.5
    original=old_hits[...,None]>=thresholds
    def cost(best):
        return (original&(best[:,None]<thresholds)).float().mean(2).amax(1)
    return cost(old[~dropped].amax(0)),cost(new.amax(0))


def fit_logistic(x,y):
    # Jointly solve two logistic regressions with fractional targets.
    x,y=x.double(),y.double()
    mu=x.mean(0)
    sd=x.std(0,unbiased=False).clamp_min(1e-6)
    z=torch.cat([(x-mu)/sd,torch.ones_like(x[:,:1])],1)
    reg=torch.eye(z.shape[1],dtype=z.dtype,device=z.device)*(.001*len(x))
    reg[-1,-1]=0
    w=z.new_zeros((z.shape[1],2))
    w[-1]=torch.logit(y.mean(0).clamp(.0001,.9999))
    for _ in range(12):
        p=(z@w).sigmoid()
        grad=z.T@(p-y)+reg@w
        hess=z.T[None]@((p*(1-p)).T[:,:,None]*z[None])+reg
        w-=torch.linalg.solve(hess,grad.T.unsqueeze(-1)).squeeze(-1).T
    a=w[:-1]/sd[:,None]
    return a.float(),(w[-1]-mu@a).float()


class Risk(Backup):
    def __init__(self,model,device):
        super().__init__(model,'old')
        self.rng=torch.Generator(device=device).manual_seed(dist_utils.get_rank())

    def _regather(self,module,args,output):
        self.batch+=1
        self.selected_override=None
        p=output['pool']
        if self.mode!='old':
            new=[]
            self.rows=[]
            for j,old in enumerate(p['selected_local']):
                slots,x,add=role_features({k:p[k][j] for k in KEYS})
                if self.mode=='random':
                    scores=torch.rand(len(x),device=x.device,generator=self.rng)
                else:
                    scores=(x@self.w+self.b)[:,MODES.index(self.mode)]
                picked=select_risk(old,slots,add,scores)
                new.append(picked)
                if self.mode=='random':
                    self.rows.append((x[(old!=picked)[slots]],old!=picked))
            self.selected_override=torch.stack(new)
        return QualifiedSwapContext._regather(self,module,args,output)

    def record(self,module,args,output):
        if self.targets is not None:
            super().record(module,args,output)


def train(cfg,ctx,device):
    loader=dist_utils.warp_loader(cfg.train_dataloader,shuffle=True)
    rank=dist_utils.get_rank()
    loader.generator=torch.Generator().manual_seed(rank)
    loader.sampler.seed=0
    loader.set_epoch(85)
    loader.sampler.set_epoch(85)
    dist_utils.setup_seed(rank)
    if len(loader)!=404 or loader.batch_size!=2:
        raise RuntimeError('Need epoch85, batch16')
    it=iter(loader)
    ids,rows=[],[]
    for step in range(160):
        images,targets=next(it)
        ids.extend(int(t['image_id']) for t in targets)
        images=images.to(device)
        if images.shape[-2:]!=(640,640):
            raise RuntimeError('Wrong input size')
        ctx.mode='old'
        old,_=model_forward(ctx.model,images,step==0)
        ctx.mode='random'
        new,_=model_forward(ctx.model,images,step==0)
        for j,((x,dropped),target) in enumerate(zip(ctx.rows,targets)):
            t={k:target[k].to(device) for k in ('boxes','labels')}
            y=torch.stack(targets_after(budget(old,j,t),budget(new,j,t),dropped),1)
            rows.append(torch.cat([x,y],1))
    traces=dist_utils.all_gather(ids)
    fit={v for trace in traces for v in trace[:256]}
    holdout={v for trace in traces for v in trace[256:]}
    if len(fit)!=2048 or len(holdout)!=512 or fit&holdout:
        raise RuntimeError('Overlapping calibration images')
    shards=[None]*8 if rank==0 else None
    torch.distributed.gather_object((torch.cat(rows[:256]).cpu(),torch.cat(rows[256:]).cpu()),
                                    object_gather_list=shards,dst=0)
    report={}
    d=rows[0].shape[1]-2
    ctx.w=torch.empty(d,2,device=device)
    ctx.b=torch.empty(2,device=device)
    if rank==0:
        trainset,valid=[torch.cat(items) for items in zip(*shards)]
        w,b=fit_logistic(trainset[:,:d],trainset[:,d:])
        if not (torch.isfinite(w).all() and torch.isfinite(b).all() and (trainset[:,d:].sum(0)>0).all()):
            raise RuntimeError('Invalid risk fit')
        ctx.w.copy_(w)
        ctx.b.copy_(b)
        preds=(valid[:,:d]@w+b).sigmoid()
        report=dict(fit_images=len(fit),heldout_images=len(holdout),fit_rows=len(trainset),
                    heldout_rows=len(valid),features=d,train_means=trainset[:,d:].mean(0).tolist(),
                    test_means=valid[:,d:].mean(0).tolist(),
                    prediction_means=preds.mean(0).tolist(),
                    mse_against_response=((preds-valid[:,d+1:])**2).mean(0).tolist(),
                    label_disagreement=float((valid[:,d]!=valid[:,d+1]).float().mean()))
    torch.distributed.broadcast(ctx.w,0)
    torch.distributed.broadcast(ctx.b,0)
    return report


@torch.no_grad()
def run(args):
    dist_utils.setup_distributed(seed=0)
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    cfg,model,meta=build_model(args)
    model.to(device).eval()
    frozen=snapshot_frozen_state(model)
    criterion=cfg.criterion.to(device).eval()
    prior=json.loads(args.reference_report.read_text())['cases']
    ref=meta['expected_metrics']
    if (meta['epoch']!=85 or prior['original_cached']['metrics12']!=ref or dist_utils.get_world_size()!=8
            or criterion.weight_dict.get('loss_ddf',0.) or model.frontend.query_gate is not None):
        raise ValueError('Need the same frozen detector as 25046')
    if dist_utils.is_main_process():
        args.output.mkdir(exist_ok=False)
        write_json(args.output/'settings.json',dict(meta,reference_report=str(args.reference_report),
                   modes=MODES,geometry_head=False,detector_updates=0))
    val=dist_utils.warp_loader(cfg.val_dataloader,shuffle=False)
    cases={'original':evaluate_model(cfg,model,criterion,val,device,85),'coarse_cached':prior['coarse']}
    if cases['original']['metrics12']!=ref:
        raise RuntimeError('Frozen detector baseline mismatch')
    records={}
    with Risk(model,device) as ctx:
        fit=train(cfg,ctx,device)
        if dist_utils.is_main_process():
            write_json(args.output/'fit.json',fit)
            torch.save(dict(w=ctx.w.cpu(),b=ctx.b.cpu(),modes=MODES),args.output/'readout.pt')
        for mode in MODES:
            ctx.mode,ctx.batch,ctx.records=mode,-1,{}
            result=evaluate_model(cfg,model,criterion,RecordingLoader(val,ctx),device,85)
            shards=[None]*8 if dist_utils.is_main_process() else None
            torch.distributed.gather_object(ctx.records,object_gather_list=shards,dst=0)
            if dist_utils.is_main_process():
                rows=[pair for shard in shards for pair in shard.items()]
                records[mode]=dict(rows)
                if len(rows)!=548 or len(records[mode])!=548:
                    raise RuntimeError('Invalid image count')
                result.update(replacements=sum(len(x['incoming']) for _,x in rows),
                              delta_points=[100*(x-y) for x,y in zip(result['metrics12'],ref)])
                cases[mode]=result
    check_frozen_state(model,frozen)
    if dist_utils.is_main_process():
        coarse=torch.load(args.reference_report.with_name('records.pt'),map_location='cpu',weights_only=False)['coarse']
        diff={}
        for name,view in records.items():
            if view.keys()!=coarse.keys() or any(view[k]['incoming']!=coarse[k]['incoming'] for k in coarse):
                raise RuntimeError('Changed incoming candidate list')
            diff[name+'_vs_coarse']=sum(len(set(view[k]['selected'].tolist())-set(coarse[k]['selected'].tolist()))
                                        for k in coarse)
        diff['response_vs_static']=sum(len(set(records['response'][k]['selected'].tolist())-
                                            set(records['static'][k]['selected'].tolist())) for k in coarse)
        torch.save(records,args.output/'records.pt')
        write_json(args.output/'report.json',dict(cases=cases,original_exact=True,fit=fit,
            frozen_state_exact=True,incoming_equal=True,different_members_per_arm=diff))
    torch.distributed.barrier()
    dist_utils.cleanup()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','reference','reference-report','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
