"""Do two real decoder endpoints agree with the sign of the change in localization?"""
import json
from pathlib import Path
import torch
from faster_coco_eval import COCO
import yaml
from c_reference_gate_replay_20261217 import CACHE, _iou, evaluate


def direction_statistics(group):
    y,signal=torch.cat(group).double().T
    active=signal>0
    return dict(n=len(y),sign_accuracy=float((active==(y>0)).double().mean()),
        balanced_accuracy=float((active[y>0].double().mean()+(~active[y<=0]).double().mean())/2),
        probability_improved_when_active=float((y[active]>0).double().mean()),
        probability_improved_when_inactive=float((y[~active]>0).double().mean()),
        correlation=float(torch.corrcoef(torch.stack([y,signal]))[0,1]),
        all_delta=float(y.mean()),active_contribution=float((y*active).mean()),
        gt_positive_contribution=float(y.clamp_min(0).mean()))


def main():
    src=torch.load(CACHE,map_location='cpu',weights_only=False)
    conf=yaml.safe_load(Path(src['initialization']['config']).read_text())
    coco=COCO(conf['val_dataloader']['dataset']['ann_file'])
    prior=json.loads(Path(__file__).with_name('c_reference_gate_replay_20261217.json').read_text())
    reference=prior['metrics']['original']
    groups={'all':[],'small':[]}
    count=0
    records={}
    gen=torch.Generator().manual_seed(0)
    for image_id,row in sorted(src['images'].items()):
        old,new=[row['final'][k] for k in ('original','geometry')]
        category=old['pred_logits'].argmax(-1,keepdim=True)
        diff=(new['pred_logits']-old['pred_logits']).gather(1,category).flatten()
        high=diff>0
        count+=int(high.sum())
        random=high[torch.randperm(len(high),generator=gen)]
        assert random.sum()==high.sum()
        gt=row['gt_boxes']
        if len(gt):
            base,owner=_iou(old['pred_boxes'],gt).max(1)
            after=_iou(new['pred_boxes'],gt)[torch.arange(len(high)),owner]
            values=torch.stack([after-base,diff],-1)
            groups['all'].append(values[base>=.5])
            groups['small'].append(values[(base>=.5)&row['gt_small'][owner]])
        cases={}
        for key,mask,move_boxes,move_logits in [
                ('paired',high,True,True),('boxes_only',high,True,False),
                ('logits_only',high,False,True),('random_boxes',random,True,False)]:
            boxes=torch.where(mask[:,None],new['pred_boxes'],old['pred_boxes']) if move_boxes else old['pred_boxes']
            logits=torch.where(mask[:,None],new['pred_logits'],old['pred_logits']) if move_logits else old['pred_logits']
            ids=logits.sigmoid().flatten().topk(300).indices if move_logits else old['top300_indices']
            cases[key]=dict(pred_boxes=boxes,pred_logits=logits,top300_indices=ids)
        records[image_id]=dict(final=cases)
    summary={k:direction_statistics(group) for k,group in groups.items()}
    assert summary['all']['n']==68395 and summary['small']['n']==41791
    delta={k:[100*(a-b) for a,b in zip(evaluate(records,coco,k),reference)] for k in cases}
    report=dict(source=str(CACHE),count=count,images=len(records),groups=summary,delta_points=delta,
        method='At fixed slot, use change of original final top-class logit under 24963 geometry ON. '
               'Take ON at positive change. Per-image random permutation of same flags for box control. '
               'Recombination of two real endpoints, not a C-only rule or a single model forward.')
    print(count,summary,{k:v[:4] for k,v in delta.items()})
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
