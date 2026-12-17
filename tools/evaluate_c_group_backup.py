"""Protect one original alternative per C leader, versus protection by score alone."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.evaluate_c_redundant_slots import (
    QualifiedSwapContext, RecordingLoader, _iou, dist_utils, distributed_padding_mask,
    evaluate_model, build_model, write_json, snapshot_frozen_state, check_frozen_state,
)


def protect(old,coarse,boss):
    n=len(old)
    slot=torch.arange(n,device=old.device)
    first=torch.full_like(old,n)
    pos=slot[boss>=0]
    first.scatter_reduce_(0,boss[pos],pos,reduce='amin')
    removed=coarse!=old
    outgoing=removed&(boss>=0)&(first[boss.clamp_min(0)]!=slot)
    seq=coarse[removed]
    add=seq[:len(slot[outgoing])]
    backup,rank=old.clone(),old.clone()
    backup[outgoing]=add
    rank[slot[removed][len(seq)-len(add):]]=add
    return dict(backup=backup,rank=rank,coarse=coarse)


def group_plans(boxes,native,logits,old):
    score,labels=logits.max(1)
    order=score.argsort(descending=True,stable=True)
    n=len(old)
    if not torch.equal(order[:n],old):
        raise ValueError('Unexpected C ranking')
    cls=labels[order]
    base=native[order,cls]
    prob=score[order].sigmoid()
    edges=((cls[:,None]==cls[None,:n])&(base[:,None]<base[None,:n])).tril(-1)
    edges&=_iou(boxes[order],boxes[old])>=.5
    edges=edges&~edges[:n].any(1)[None,:]
    covered,boss=(edges*prob[None,:n]).max(1)
    chosen=(prob*(1-covered)).argsort(descending=True,stable=True)[:n]
    removed=~torch.zeros_like(prob,dtype=torch.bool).scatter_(0,chosen,True)[:n]
    coarse=old.clone()
    coarse[removed]=order[chosen[chosen>=n]]
    return protect(old,coarse,boss[:n].masked_fill(covered[:n]==0,-1))


class Backup(QualifiedSwapContext):
    def __init__(self,model,mode):
        super().__init__(model)
        self.model,self.mode=model,mode
        self.records,self.batch,self.targets={},-1,None

    @torch.no_grad()
    def _regather(self,module,args,output):
        self.batch+=1
        p=output['pool']
        rows=zip(p['boxes'],p['base_logits'],p['logits'],p['selected_local'])
        self.selected_override=torch.stack([group_plans(*row)[self.mode] for row in rows])
        return super()._regather(module,args,output)

    def record(self,module,args,output):
        pad=distributed_padding_mask(dist_utils.get_rank(),self.batch,4,8,548,len(self.targets))
        for i,t in enumerate(self.targets):
            if not pad[i]:
                old=self.original_pool['selected_local'][i]
                new=self.selected_override[i]
                self.records[int(t['image_id'])]=dict(
                    original=old.cpu(),selected=new.cpu(),incoming=new[new!=old].cpu().tolist(),
                    pred_logits=output['pred_logits'][i].cpu(),pred_boxes=output['pred_boxes'][i].cpu(),
                    top300_indices=output['pred_logits'][i].sigmoid().flatten().topk(300).indices.cpu())

    def __enter__(self):
        super().__enter__()
        self._handles.append(self.model.register_forward_hook(self.record))
        return self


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
    if (meta['epoch']!=85 or prior['original']['metrics12']!=ref or dist_utils.get_world_size()!=8
            or criterion.weight_dict.get('loss_ddf',0.) or model.frontend.query_gate is not None):
        raise ValueError('Need the same frozen detector as 25045')
    modes=('coarse','backup','rank')
    if dist_utils.is_main_process():
        args.output.mkdir(exist_ok=False)
        write_json(args.output/'settings.json',dict(meta,reference_report=str(args.reference_report),
                   modes=modes,updates=0,geometry_head=False))
    val=dist_utils.warp_loader(cfg.val_dataloader,shuffle=False)
    cases={'original_cached':prior['original']}
    records={}
    for mode in modes:
        with Backup(model,mode) as ctx:
            result=evaluate_model(cfg,model,criterion,RecordingLoader(val,ctx),device,85)
            shards=[None]*8 if dist_utils.is_main_process() else None
            torch.distributed.gather_object(ctx.records,object_gather_list=shards,dst=0)
        if mode=='coarse' and result['metrics12']!=prior['coarse']['metrics12']:
            raise RuntimeError('25045 coarse not reproduced')
        if dist_utils.is_main_process():
            rows=[pair for shard in shards for pair in shard.items()]
            records[mode]=dict(rows)
            if len(rows)!=548 or len(records[mode])!=548:
                raise RuntimeError('Invalid image count')
            changes=sum(len(x['incoming']) for _,x in rows)
            if changes!={'coarse':17882,'backup':7829,'rank':7829}[mode]:
                raise RuntimeError('Outgoing count differs from reference screen')
            result.update(replacements=changes,changed_images=sum(bool(x['incoming']) for _,x in rows),
                          delta_points=[100*(x-y) for x,y in zip(result['metrics12'],ref)])
            cases[mode]=result
    check_frozen_state(model,frozen)
    torch.distributed.barrier()
    if dist_utils.is_main_process():
        a,b=records['backup'],records['rank']
        if a.keys()!=b.keys() or any(a[k]['incoming']!=b[k]['incoming'] for k in a):
            raise RuntimeError('Unequal incoming candidate lists')
        differing=sum(int((a[k]['selected']!=b[k]['selected']).sum()) for k in a)
        distinct=sum(len(set(a[k]['selected'].tolist())-set(b[k]['selected'].tolist())) for k in a)
        if not distinct:
            raise RuntimeError('Protection rules did not change membership')
        torch.save(records,args.output/'records.pt')
        write_json(args.output/'report.json',dict(cases=cases,coarse_metrics_exact=True,
            frozen_state_exact=True,updates=0,incoming_equal=True,different_slots=differing,
            different_members_per_arm=distinct))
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
