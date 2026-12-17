"""Diagnostic output recombination from 24965. No model update or validation fitting."""
import json
from pathlib import Path
import sys

from faster_coco_eval import COCO
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.c_box_vote import vote
from tools.c_qualified_missed_ranking import _iou
from tools.c_precision_challenge import NATIVE, BASE
from c_qualified_oracle_ap_20261217 import evaluate
from c_reference_response_20261217 import edges, CACHE


def gates(original, moved, vote_box, count):
    dx, dv = edges(moved)-edges(original), edges(vote_box)-edges(original)
    agree = (dx*dv).sum(-1)>0
    return dict(agree=(count>0)&agree, oppose=(count>0)&~agree, isolated=count==0)


def main():
    sample = torch.tensor([[.2,.2,.5,.5]]).expand(3,4)
    delta = torch.tensor([.03,0.,0.,0.])
    test = gates(sample,sample+delta,sample+delta*torch.tensor([[1],[-1],[0]]),torch.tensor([1,2,0]))
    assert torch.equal(torch.stack(list(test.values())),torch.eye(3).bool())
    cache=torch.load(CACHE,map_location='cpu',weights_only=False)['images']
    src=torch.load(NATIVE,map_location='cpu',weights_only=False)
    meta, baseline=src['initialization'],src['images']
    assert len(cache)==548 and cache.keys()==baseline.keys()
    coco=COCO(yaml.safe_load(Path(meta['config']).read_text())['val_dataloader']['dataset']['ann_file'])
    records,counts={},{}
    ids=sorted(cache)
    for start in range(0,len(ids),8):
        batch=ids[start:start+8]
        boxes,logits=[torch.stack([baseline[i]['pool'][k] for i in batch]) for k in ('boxes','logits')]
        selected=torch.stack([baseline[i]['modes']['original']['selected_local'] for i in batch])
        voted,count=vote(boxes,logits,logits,selected)
        for j,i in enumerate(batch):
            row=cache[i]
            idx=selected[j]
            assert torch.equal(row['selected_local'],idx) and torch.equal(row['coarse_boxes_original'],boxes[j])
            masks=gates(boxes[j,idx],row['coarse_boxes_geometry'][idx],voted[j],count[j])
            assert (torch.stack(list(masks.values())).sum(0)==1).all()
            original,moved=[row['final'][k] for k in ('original','geometry')]
            if len(row['gt_boxes']):
                overlap=_iou(original['pred_boxes'],row['gt_boxes'])
                best,gt=overlap.max(1)
                alternative=_iou(moved['pred_boxes'],row['gt_boxes'])[torch.arange(len(idx)),gt]
                masks['gt_assisted']=(best>=.5)&(alternative>best)
            else:
                masks['gt_assisted']=torch.zeros_like(idx,dtype=torch.bool)
            cases={'original':original,'geometry':moved}
            for mode,mask in masks.items():
                counts[mode]=counts.get(mode,0)+int(mask.sum())
                new={k:torch.where(mask[:,None],moved[k],original[k]) for k in ('pred_logits','pred_boxes')}
                new['top300_indices']=new['pred_logits'].sigmoid().flatten().topk(300).indices
                cases[mode]=new
            records[i]=dict(final=cases)
    metrics={k:evaluate(records,coco,k) for k in cases}
    expected={'original':meta['expected_metrics'],'geometry':json.loads(
        (BASE/'c_coarse_boundary_geometry_20261217/results/comparison_step_200.json').read_text())['geometry_on']['metrics12']}
    diff={k:[100*(a-b) for a,b in zip(metrics[k],expected[k])] for k in expected}
    delta={k:[100*(a-b) for a,b in zip(values,metrics['original'])] for k,values in metrics.items()}
    print('source max error points', {k:max(map(abs,v)) for k,v in diff.items()})
    print(counts, {k:[round(x,6) for x in v[:4]] for k,v in delta.items()})
    assert max(abs(x) for v in diff.values() for x in v) < 1e-5
    result=dict(cache=str(CACHE),images=len(cache),counts=counts,metrics=metrics,delta_points=delta,
        reference_error_points=diff,protocol='Take full output tuple for each selected query from geometry ON if gated, original otherwise; reselect Top300 for mixtures. GT diagnostic chooses improved IoU for original nearest GT at IoU>=.5. No per-image fitting.',
        limitation='Mixtures of outputs from two contexts; no single-pass claim. GT gate is retrospective, not a bound.')
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
