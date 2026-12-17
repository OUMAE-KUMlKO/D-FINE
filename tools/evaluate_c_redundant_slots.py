"""Reallocate C slots using overlap consensus, without editing the native tuples."""
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.c_qualified_missed_ranking import _iou


from tools.evaluate_c_edge_readout import (
    QualifiedSwapContext, CoarseBoundaryGeometryHead, RecordingLoader,
    dist_utils, distributed_padding_mask, evaluate_model, build_model, write_json,
    snapshot_frozen_state, check_frozen_state,
)
import os
import argparse
import traceback


def plans(original,shifted,native,logits,selected):
    order=logits.amax(-1).argsort(descending=True,stable=True)
    n=len(selected)
    if not torch.equal(order[:n],selected):
        raise ValueError('Unexpected C ranking')
    overlap=_iou(original,original[selected])>=.5
    corrected=_iou(shifted,shifted[selected])>=.5
    overlap,corrected=overlap[order],corrected[order]
    cls=logits[selected].argmax(1)
    strength=native[selected,cls]
    edges=(overlap[:n]&corrected[:n]&(cls[:,None]==cls[None,:])
           &(strength[:,None]<strength[None,:])).tril(-1)
    # Only uncontested leaders can displace another candidate.
    redundant=(edges&~edges.any(1)[None,:]).any(1)
    slots=torch.where(redundant)[0]
    novel=order[n:][~(overlap[n:]|corrected[n:]).any(1)]
    count=min(len(novel),len(slots))
    result={}
    for dest,where in [('duplicate',slots[len(slots)-count:]),('tail',torch.arange(n-count,n,device=order.device))]:
        for source,add in [('novel',novel[:count]),('next',order[n:n+count])]:
            new=selected.clone()
            new[where]=add
            result[dest+'_'+source]=new
    return result


def allocate(original,shifted,native,logits,selected):
    score,labels=logits.max(1)
    order=score.argsort(descending=True,stable=True)
    n=len(selected)
    if not torch.equal(order[:n],selected):
        raise ValueError('Unexpected C ranking')
    cls=labels[order]
    base=native[order,cls]
    prob=score[order].sigmoid()
    agreement=(cls[:,None]==cls[None,:n])&(base[:,None]<base[None,:n])
    overlap=(_iou(original[order],original[selected])>=.5)&agreement.tril(-1)
    confirmed=overlap&(_iou(shifted[order],shifted[selected])>=.5)
    result={}
    for name,edges in [('coarse',overlap),('dual',confirmed)]:
        leader=~edges[:n].any(1)
        covered=((edges&leader[None,:])*prob[None,:n]).amax(1)
        chosen=(prob*(1-covered)).argsort(descending=True,stable=True)[:n]
        removed=~torch.zeros_like(prob,dtype=torch.bool).scatter_(0,chosen,True)[:n]
        additions=order[chosen[chosen>=n]]
        new=selected.clone()
        new[removed]=additions
        result[name]=new
    tail=selected.clone()
    tail[n-len(additions):]=additions
    result['tail']=tail
    return result


class Competition(QualifiedSwapContext):
    def __init__(self,model,head,mode):
        super().__init__(model)
        self.head,self.mode=head,mode
        self.records,self.batch,self.targets={},-1,None

    @torch.no_grad()
    def _regather(self,module,args,output):
        self.batch+=1
        p=output['pool']
        wh=p['boxes'].new_tensor(args[3].shape[-2:][::-1])*self.frontend.feature_stride
        moved=self.head(self.raw_evidence,p['coarse_unact'],wh)['boxes']
        selected=p['selected_local']
        plans_by_image=[allocate(*row) for row in zip(p['boxes'],moved,p['base_logits'],p['logits'],selected)]
        self.selected_override=torch.stack([row[self.mode] for row in plans_by_image])
        result=super()._regather(module,args,output)
        pad=distributed_padding_mask(dist_utils.get_rank(),self.batch,4,8,548,len(self.targets))
        for i,t in enumerate(self.targets):
            if not pad[i]:
                changed=selected[i]!=self.selected_override[i]
                self.records[int(t['image_id'])]=self.selected_override[i][changed].cpu().tolist()
        return result


def run(args):
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected eight GPUs')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg, model, meta = build_model(args)
    payload = torch.load(args.geometry_checkpoint, map_location='cpu', weights_only=False)
    if (meta['epoch'] != 85 or round(meta['expected_metrics'][0]*100,6) != 30.354534
            or payload['initialization']['expected_metrics'] != meta['expected_metrics']
            or payload['step'] != 200 or not payload['original_detector_frozen']):
        raise RuntimeError('Require 24963 step200 head trained on this frozen source')
    head = CoarseBoundaryGeometryHead()
    head.load_state_dict(payload['head'], strict=True)
    head.to(device).eval().requires_grad_(False)
    model.to(device).eval()
    frozen = snapshot_frozen_state(model)
    criterion = cfg.criterion.to(device).eval()
    if criterion.weight_dict.get('loss_ddf', 0.) or model.frontend.query_gate is not None:
        raise ValueError('Expected DDF off and unchanged scoring')
    if dist_utils.is_main_process():
        args.output.mkdir(exist_ok=False)
        write_json(args.output/'settings.json', dict(meta, geometry_checkpoint=str(args.geometry_checkpoint),
                   modes=['original','dual','tail','coarse'], updates=0, changed='C selected identities only'))
    val = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    cases = {'original': evaluate_model(cfg, model, criterion, val, device, 85)}
    ref = cases['original']['metrics12']
    if ref != meta['expected_metrics']:
        raise RuntimeError('Original 12 metrics mismatch')
    for mode in ('dual','tail','coarse'):
        with Competition(model, head, mode) as ctx:
            result = evaluate_model(cfg, model, criterion, RecordingLoader(val, ctx), device, 85)
            rows = [x for shard in dist_utils.all_gather(ctx.records) for x in shard.items()]
        if len(rows) != 548 or len(dict(rows)) != 548:
            raise RuntimeError('Require 548 unique nonpadding images')
        if mode=='dual':
            reference=dict(rows)
        if mode=='tail' and reference!=dict(rows):
            raise RuntimeError('Unequal incoming candidates')
        count=sum(len(x) for _,x in rows)
        expected=17882 if mode=='coarse' else 17796
        result['cpu_precheck_replacements']=expected
        if count==0:
            raise RuntimeError('Empty intervention')
        result.update(query_tuple_from_original_pool=True, replacements=count,
                      changed_images=sum(bool(x) for _,x in rows),
                      delta_points=[100*(m-b) for m,b in zip(result['metrics12'],ref)])
        cases[mode]=result
    check_frozen_state(model,frozen)
    torch.distributed.barrier()
    if dist_utils.is_main_process():
        write_json(args.output/'report.json',dict(cases=cases,original_metrics_exact=True,
            frozen_state_exact=True,updates=0,dual_tail_incoming_equal=True))
    dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'geometry-checkpoint', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
