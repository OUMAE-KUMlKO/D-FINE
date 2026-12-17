"""Separate ground-truth eligibility from knowing the sign of a geometry intervention."""
import json
from pathlib import Path

import torch
import yaml
from faster_coco_eval import COCO
from c_reference_gate_replay_20261217 import CACHE,NATIVE,_iou,evaluate


def main():
    base=torch.load(NATIVE,map_location='cpu',weights_only=False)
    rows=torch.load(CACHE,map_location='cpu',weights_only=False)['images']
    prior=json.loads(Path(__file__).with_name('c_reference_gate_replay_20261217.json').read_text())
    meta=base['initialization']
    coco=COCO(yaml.safe_load(Path(meta['config']).read_text())['val_dataloader']['dataset']['ann_file'])
    assert len(rows)==548 and rows.keys()==base['images'].keys()
    records,counts={},{}
    bins={'ineligible':0,'eligible':0,'positive':0}
    rng=torch.Generator().manual_seed(0)
    for im,row in sorted(rows.items()):
        a,b=[row['final'][k] for k in ('original','geometry')]
        src=base['images'][im]
        sel=row['selected_local']
        assert torch.equal(src['modes']['original']['selected_local'],sel)
        confident=src['pool']['logits'][sel].amax(1)>=0
        truth=row['gt_boxes']
        ok=positive=torch.zeros(len(sel),dtype=torch.bool)
        if len(truth):
            pre,owner=_iou(a['pred_boxes'],truth).max(1)
            ok=pre>=.5
            positive=ok&(_iou(b['pred_boxes'],truth)[torch.arange(len(sel)),owner]>pre)
        auto=ok.nonzero().flatten()
        control=torch.zeros_like(ok)
        control[auto[torch.randperm(len(auto),generator=rng)[:int(positive.sum())]]]=True
        assert int(control.sum())==int(positive.sum()) and not (control&~ok).any()
        for k,m in [('ineligible',~ok),('eligible',ok),('positive',positive)]:
            bins[k]+=int((m&confident).sum())
        cases={}
        for key,mask in [('eligible',ok),('ineligible',~ok),('eligible_same_count_random',control),('c_max_ge_half',confident)]:
            counts[key]=counts.get(key,0)+int(mask.sum())
            final={k:torch.where(mask[:,None],b[k],a[k]) for k in ('pred_boxes','pred_logits')}
            final['top300_indices']=final['pred_logits'].sigmoid().flatten().topk(300).indices
            cases[key]=final
        records[im]=dict(final=cases)
    assert counts['eligible_same_count_random']==prior['counts']['gt_assisted']
    metrics={mode:evaluate(records,coco,mode) for mode in cases}
    delta={k:[100*(x-y) for x,y in zip(v,prior['metrics']['original'])] for k,v in metrics.items()}
    report=dict(source=str(CACHE),counts=counts,confident_breakdown=bins,metrics=metrics,delta_points=delta,
        method='Recombine cached ON/OFF final outputs at unchanged slots; eligibility is class-agnostic original best IoU>=0.5. Random control uses exactly the per-image retrospective win count within eligible queries, seed0. Cmax>=0.5 uses no GT for the gate.',
        limitation='Not the result of an actual gated forward or a bound. Quota counts and eligibility depend on GT.')
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(counts,bins,{k:[round(x,5) for x in v[:4]] for k,v in delta.items()})


if __name__=='__main__':
    main()
