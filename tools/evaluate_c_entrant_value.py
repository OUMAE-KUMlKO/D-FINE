"""Compare new query coverage with and without hits already supplied by retained C queries."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.evaluate_c_coverage_risk import (
    Risk, QualifiedSwapContext, RecordingLoader, KEYS, _iou, role_features, select_risk,
    budget, fit_logistic, model_forward, dist_utils, build_model, evaluate_model, write_json,
    snapshot_frozen_state, check_frozen_state,
)

MODES=('hit','unique')


def entry_targets(matrix,enter):
    hits=matrix[enter]
    if not matrix.shape[1]:
        return (matrix.new_zeros(len(hits)),)*2
    thresholds=torch.arange(10,device=matrix.device)*.05+.5
    success=hits[...,None]>=thresholds
    uncovered=matrix[~enter].amax(0)[:,None]<thresholds
    return success.float().mean(2).amax(1),(success&uncovered).float().mean(2).amax(1)


def entrant_features(p,evidence,w,b):
    boxes,native,logits,old,_=[p[k] for k in KEYS]
    slots,x,add=role_features(p)
    risks=x@w+b
    new=select_risk(old,slots,add,risks[:,0] if risks.ndim==2 else risks)
    out=old!=new
    n,k=len(old),len(add)
    score,cls=logits.max(1)
    order=score.argsort(descending=True,stable=True)
    pred=native.gather(1,cls[:,None]).squeeze(1)
    iou=_iou(boxes[order],boxes[old])
    same=(cls[order,None]==cls[None,old])
    edges=(same&(pred[order,None]<pred[None,old])&(iou>=.5)).tril(-1)
    leader=~edges[:n].any(1)
    seen=((edges[n:]&leader[None,:])*score[old].sigmoid()[None,:]).amax(1)
    utility=score[order[n:]].sigmoid()*(1-seen)
    idx=utility.argsort(descending=True,stable=True)[:2*k]
    options=order[n:][idx]
    if not torch.equal(options[:k],add) or len(options)!=2*k:
        raise RuntimeError('Static incoming choices or alternative pool mismatch')
    retained=iou[n:][idx]*(~out)
    overlap,slot=(retained*same[n:][idx]).max(1)
    active=(overlap>0).float()[:,None]
    partner=old[slot]
    a=evidence[options].flatten(2)
    other=evidence[partner].flatten(2)
    margin=logits[options].topk(2,dim=1).values
    own=torch.stack([score[options],pred[options],score[options].sigmoid(),utility[idx],
                     margin[:,0]-margin[:,1],idx.float()/len(order),
                     retained.amax(1),overlap,(retained>=.5).float().sum(1).log1p()],1)
    x=torch.cat([own,(boxes[options,2:]*640).clamp_min(.01).log(),a.abs().mean(2),
                 torch.stack([score[partner],pred[partner]],1)*active,
                 F.cosine_similarity(a,other,dim=2)*active,(a-other).abs().mean(2)*active],1)
    return out,options,x


def choose_entries(old,out,options,rank):
    new=old.clone()
    new[out]=options[rank.argsort(descending=True,stable=True)[:len(options)//2]]
    return new


class Entrants(Risk):
    def _regather(self,module,args,output):
        self.batch+=1
        p=output['pool']
        if self.mode!='second':
            ev=self.raw_evidence.reshape(*p['boxes'].shape[:2],4,3,32)
            self.options=[entrant_features({k:p[k][j] for k in KEYS},ev[j],self.static_w,self.static_b)
                          for j in range(len(ev))]
        chosen=[]
        self.rows=[]
        for old,(out,options,x) in zip(p['selected_local'],self.options):
            half=len(options)//2
            if self.mode in MODES:
                new=choose_entries(old,out,options,(x@self.w+self.b)[:,MODES.index(self.mode)])
            else:
                start=half if self.mode=='second' else 0
                new=old.clone()
                new[out]=options[start:start+half]
                self.rows.append((x[start:start+half],out))
            chosen.append(new)
        self.selected_override=torch.stack(chosen)
        return QualifiedSwapContext._regather(self,module,args,output)


def calibrate(cfg,ctx,device):
    loader=dist_utils.warp_loader(cfg.train_dataloader,shuffle=True)
    rank=dist_utils.get_rank()
    loader.generator=torch.Generator().manual_seed(rank)
    loader.sampler.seed=0
    loader.set_epoch(85)
    loader.sampler.set_epoch(85)
    dist_utils.setup_seed(rank)
    if len(loader)!=404 or loader.batch_size!=2:
        raise RuntimeError('Need epoch85 batch16')
    it=iter(loader)
    ids,rows=[],[]
    for step in range(320):
        images,targets=next(it)
        ids.extend(int(t['image_id']) for t in targets)
        if step<160:
            continue
        images=images.to(device)
        if images.shape[-2:]!=(640,640):
            raise RuntimeError('Wrong input size')
        for mode in ('first','second'):
            ctx.mode=mode
            pred,_=model_forward(ctx.model,images,step==160)
            for j,((x,enter),target) in enumerate(zip(ctx.rows,targets)):
                truth={k:target[k].to(device) for k in ('boxes','labels')}
                y=torch.stack(entry_targets(budget(pred,j,truth),enter),1)
                rows.append(torch.cat([x,y],1))
    traces=dist_utils.all_gather(ids)
    skipped={v for trace in traces for v in trace[:320]}
    fit={v for trace in traces for v in trace[320:576]}
    holdout={v for trace in traces for v in trace[576:]}
    if (len(fit)!=2048 or len(holdout)!=512 or fit&holdout or (fit|holdout)&skipped or len(skipped)!=2560):
        raise RuntimeError('Overlapping calibration images')
    shards=[None]*8 if rank==0 else None
    torch.distributed.gather_object((torch.cat(rows[:512]).cpu(),torch.cat(rows[512:]).cpu()),
                                    object_gather_list=shards,dst=0)
    report={}
    d=rows[0].shape[1]-2
    ctx.w=torch.empty(d,2,device=device)
    ctx.b=torch.empty(2,device=device)
    if rank==0:
        trainset,valid=[torch.cat(items) for items in zip(*shards)]
        w,b=fit_logistic(trainset[:,:d],trainset[:,d:])
        if not (torch.isfinite(w).all() and torch.isfinite(b).all() and (trainset[:,d:].sum(0)>0).all()):
            raise RuntimeError('Invalid entry fit')
        ctx.w.copy_(w)
        ctx.b.copy_(b)
        preds=(valid[:,:d]@w+b).sigmoid()
        report=dict(fit_images=len(fit),heldout_images=len(holdout),fit_rows=len(trainset),
                    heldout_rows=len(valid),features=d,train_means=trainset[:,d:].mean(0).tolist(),
                    test_means=valid[:,d:].mean(0).tolist(),prediction_means=preds.mean(0).tolist(),
                    mse_against_unique=((preds-valid[:,d+1:])**2).mean(0).tolist(),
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
    active=torch.load(args.reference_report.with_name('readout.pt'),map_location=device,weights_only=False)
    if (meta['epoch']!=85 or prior['original']['metrics12']!=ref or dist_utils.get_world_size()!=8
            or criterion.weight_dict.get('loss_ddf',0.) or model.frontend.query_gate is not None
            or active['modes'][0]!='static'):
        raise ValueError('Need the frozen detector and outgoing risk of 25047')
    if dist_utils.is_main_process():
        args.output.mkdir(exist_ok=False)
        write_json(args.output/'settings.json',dict(meta,reference_report=str(args.reference_report),
                   modes=MODES,detector_updates=0))
    val=dist_utils.warp_loader(cfg.val_dataloader,shuffle=False)
    cases={'original_cached':prior['original']}
    records={}
    with Entrants(model,device) as ctx:
        ctx.static_w,ctx.static_b=active['w'],active['b']
        for mode in ('static',*MODES):
            if mode=='hit':
                fit=calibrate(cfg,ctx,device)
                if dist_utils.is_main_process():
                    write_json(args.output/'fit.json',fit)
                    torch.save(dict(w=ctx.w.cpu(),b=ctx.b.cpu(),modes=MODES),args.output/'readout.pt')
            ctx.mode,ctx.batch,ctx.records=mode,-1,{}
            result=evaluate_model(cfg,model,criterion,RecordingLoader(val,ctx),device,85)
            if mode=='static' and result['metrics12']!=prior['static']['metrics12']:
                raise RuntimeError('Frozen 25047 endpoint mismatch')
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
        static=records['static']
        retained=lambda r:torch.where(r['selected']==r['original'],r['selected'],-1)
        for name in MODES:
            if any(not torch.equal(retained(records[name][i]),retained(row)) for i,row in static.items()):
                raise RuntimeError('Changed retained candidates')
        diff={a+'_vs_'+b:sum(len(set(records[a][i]['incoming'])-set(records[b][i]['incoming'])) for i in static)
              for a,b in [('hit','static'),('unique','static'),('unique','hit')]}
        torch.save(records,args.output/'records.pt')
        write_json(args.output/'report.json',dict(cases=cases,static_exact=True,fit=fit,
            frozen_state_exact=True,retained_equal=True,different_members_per_arm=diff))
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
