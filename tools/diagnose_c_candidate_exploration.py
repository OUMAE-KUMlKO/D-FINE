#!/usr/bin/env python3
"""Probe unselected C candidates under two controlled query contexts; no training."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy, box_iou
from tools.c_candidate_exploration import CandidateExplorationSelector
from tools.diagnose_c_shared_training import prepare_sample
from tools.evaluate_c_reranking_strength import build_model, write_json
from tools.train_g5_wide_evidence_full120 import wide_training_context, validate_cache_counts


@torch.no_grad()
def describe(output, target, criterion):
    logits, boxes = output['pred_logits'][0], output['pred_boxes'][0]
    indices = criterion.matcher(output, [target])['indices'][0]
    src, dst = [value.to(boxes.device) for value in indices]
    ious = box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(target['boxes']))[0]
    matched = torch.full((300,), -1, dtype=torch.long, device=boxes.device)
    quality = boxes.new_zeros(300)
    matched[src], quality[src] = dst, ious[src, dst]
    # Preserve the actual flatten class-query Top300 budget; this is a matching
    # diagnostic, not the COCO evaluator and not an AP estimate.
    top = logits.sigmoid().flatten().topk(300).indices
    allowed = torch.zeros_like(logits, dtype=torch.bool).flatten()
    allowed[top] = True
    allowed = allowed.reshape_as(logits)
    correct_output = allowed[src, target['labels'][dst]]
    coverage, probe_coverage = {}, {}
    for threshold in (.5, .75):
        covered = torch.zeros(len(target['labels']), dtype=torch.bool, device=boxes.device)
        covered[dst] = (quality[src] >= threshold) & correct_output
        coverage[str(threshold)] = covered
        probe = torch.zeros_like(covered)
        probe[dst] = (quality[src] >= threshold) & correct_output & (src>=240)
        probe_coverage[str(threshold)] = probe
    return dict(logits=logits.detach(), boxes=boxes.detach(), matched_gt=matched,
        quality=quality, coverage=coverage, probe_coverage=probe_coverage, best_iou=ious.max(1).values,
        best_gt=ious.argmax(1), ious=ious)


def summarize(base, a, b, small):
    result = dict(gt_count=len(small), small_gt_count=int(small.sum()), coverage={})
    for threshold in ('.5', '.75'):
        key=str(float(threshold))
        x,y,z=[mode['coverage'][key] for mode in (base,a,b)]
        result['coverage'][key]={}
        for name, mask in [('all', torch.ones_like(small)),('small',small)]:
            result['coverage'][key][name]=dict(baseline=int((x&mask).sum()), a=int((y&mask).sum()),
                b=int((z&mask).sum()), a_new=int((y&~x&mask).sum()), a_lost=int((x&~y&mask).sum()),
                b_new=int((z&~x&mask).sum()), b_lost=int((x&~z&mask).sum()),
                a_new_from_probe=int((a['probe_coverage'][key]&~x&mask).sum()),
                b_new_from_probe=int((b['probe_coverage'][key]&~x&mask).sum()))
    pa, pb = a['matched_gt'][240:], b['matched_gt'][240:]
    both, union = (pa>=0)&(pb>=0), (pa>=0)|(pb>=0)
    same = both & (pa==pb)
    good = (a['best_iou'][240:]>=.3)|(b['best_iou'][240:]>=.3)
    result['probe']=dict(count=60, matched_a=int((pa>=0).sum()), matched_b=int((pb>=0).sum()),
        positive_union=int(union.sum()), positive_both=int(both.sum()), same_gt=int(same.sum()),
        quality_abs_change_sum=float((a['quality'][240:]-b['quality'][240:]).abs()[union].sum()),
        same_gt_quality_abs_change_sum=float((a['quality'][240:]-b['quality'][240:]).abs()[same].sum()),
        plausible_count=int(good.sum()), best_iou_abs_change_sum=float((a['best_iou'][240:]-b['best_iou'][240:]).abs()[good].sum()),
        best_gt_changed=int(((a['best_gt'][240:]!=b['best_gt'][240:])&good).sum()))
    original_gt = base['matched_gt'][:240]
    valid = original_gt>=0
    positions=torch.arange(240,device=small.device)[valid]
    gt=original_gt[valid]
    change=a['ious'][positions,gt]-base['quality'][:240][valid]
    result['retained']=dict(original_matched=int(valid.sum()), fixed_gt_iou_delta_sum=float(change.sum()),
        improved=int((change>1e-6).sum()), worsened=int((change < -1e-6).sum()))
    return result


def sum_rows(a,b):
    return {key:sum_rows(a.get(key,{}),value) if isinstance(value,dict) else a.get(key,0)+value
            for key,value in b.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','reference','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size()!=8:
        raise ValueError('Expected one full eight-GPU node')
    rank=dist_utils.get_rank();device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    if rank==0:args.output.mkdir(parents=True,exist_ok=False)
    torch.distributed.barrier()
    cfg,model,metadata=build_model(args)
    selector=CandidateExplorationSelector()
    model.frontend.quality_rank_head=selector
    model.to(device).eval()
    criterion=cfg.criterion.to(device).eval()
    for key in ('img_folder','ann_file'):
        cfg.yaml_cfg['val_dataloader']['dataset'][key]=cfg.yaml_cfg['train_dataloader']['dataset'][key]
    dataset=cfg.val_dataloader.dataset
    chosen=random.Random(0).sample(range(len(dataset)),32)
    captured={}
    def capture(module,inputs,output):
        captured.clear()
        captured.update({key:output['pool'][key].detach().clone() for key in
                         ('ids','boxes','logits','selected_local')})
    handle=model.frontend.register_forward_hook(capture)
    rows=[];records={}
    for index in chosen[rank::8]:
        images,target,small=prepare_sample(dataset,index,device)
        image_id=int(target['image_id']);selector.set_probe(image_id)
        modes={};baseline_pool=None
        with torch.no_grad(),wide_training_context(model,checkpoint_encoding=False) as execution:
            for mode in ('baseline','A','B'):
                selector.enabled=mode!='baseline'
                if selector.enabled:selector.mode=mode
                output=model(images)
                if mode=='baseline':baseline_pool=dict(captured)
                elif any(not torch.equal(captured[key],baseline_pool[key]) for key in ('ids','boxes','logits')):
                    raise RuntimeError('Exploration changed the original candidate pool')
                modes[mode]=describe(output,target,criterion)
                modes[mode]['selected_local']=captured['selected_local'][0]
            if not torch.equal(modes['A']['selected_local'][240:],modes['B']['selected_local'][240:]):
                raise RuntimeError('A and B must test exactly the same 60 candidates at the same positions')
            if not rows:
                selector.enabled=False
                restored=model(images)
                if not all(torch.equal(restored['pred_'+key][0],modes['baseline'][key]) for key in ('logits','boxes')):
                    raise RuntimeError('Disabling exploration did not restore the original predictions')
            cache=validate_cache_counts(execution.report())
        row=summarize(modes['baseline'],modes['A'],modes['B'],small.to(device))
        rows.append(dict(image_id=image_id,dataset_index=index,summary=row,execution=cache))
        records[image_id]=dict(target={key:value.detach().cpu() for key,value in target.items() if isinstance(value,torch.Tensor)},
            small=small.cpu(),pool={key:value.cpu() for key,value in baseline_pool.items()},
            modes={name:{key:({k:v.cpu() for k,v in value.items()} if isinstance(value,dict) else value.cpu())
                          for key,value in record.items()} for name,record in modes.items()})
    handle.remove()
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise RuntimeError('Read-only probe must keep every parameter frozen')
    shards=dist_utils.all_gather(rows)
    saved=dist_utils.all_gather(records)
    if rank==0:
        rows=[r for shard in shards for r in shard]
        if len(rows)!=32 or len({r['image_id'] for r in rows})!=32:
            raise RuntimeError('Expected 32 distinct training images')
        total={}
        for row in rows:total=sum_rows(total,row['summary'])
        report=dict(passed=True,initialization=metadata,updates=0,images=32,summary=total,per_image=rows,
                    metric_scope='training-image final-Hungarian and Top300-class-budget diagnostic; not COCO AP',
                    off_predictions_exact_first_image_each_rank=True)
        write_json(args.output/'report.json',report)
        torch.save({key:value for shard in saved for key,value in shard.items()},args.output/'records.pt')
        print(json.dumps(dict(passed=True,summary=total)),flush=True)
    dist_utils.cleanup()


if __name__=='__main__':main()
