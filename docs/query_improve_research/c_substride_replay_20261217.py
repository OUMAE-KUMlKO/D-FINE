"""Predict tiny objects from selected C boxes. Screen cached response before running the decoder."""
import json
from pathlib import Path
import torch
import yaml
from faster_coco_eval import COCO
from c_reference_path_replay_20261217 import ROOT, CACHE, evaluate
from c_reference_response_20261217 import budget_matrix
from tools.c_qualified_missed_ranking import _iou


def mix(mask,base,other):
    d={k:torch.where(mask[:,None],other[k],base[k]) for k in ('pred_boxes','pred_logits')}
    d['top300_indices']=d['pred_logits'].sigmoid().flatten().topk(300).indices
    return d


def main():
    views=torch.load(ROOT/'records.pt',map_location='cpu',weights_only=False)
    src=torch.load(CACHE,map_location='cpu',weights_only=False)
    meta=src['initialization']
    coco=COCO(yaml.safe_load(Path(meta['config']).read_text())['val_dataloader']['dataset']['ann_file'])
    rng=torch.Generator().manual_seed(0)
    records,stats={},[]
    count=0
    for im,row in sorted(src['images'].items()):
        box=row['coarse_boxes_original'][row['selected_local']]
        tiny=box[:,2:].prod(1).sqrt()*640<8
        control=tiny[torch.randperm(len(tiny),generator=rng)]
        assert tiny.sum()==control.sum()
        count+=int(tiny.sum())
        orig=row['final']['original']
        top=orig['top300_indices']
        gt=row['gt_boxes']
        best,where=budget_matrix(orig['pred_boxes'],top,10,gt,row['gt_labels']).max(0)
        valid=row['gt_small']&(best>=.5)
        q=(top//10)[where[valid]]
        truth=gt[valid]
        thresh=torch.arange(10)*.05+.5
        vals=[tiny[q].float(),(truth[:,2:].prod(1).sqrt()*640<8).float()]
        cases={}
        for name,alt in [('coordinate',views['coordinate'][im]),('joint',row['final']['geometry'])]:
            cases[name]=mix(tiny,orig,alt)
            cases[name+'_control']=mix(control,orig,alt)
            overlaps=_iou(alt['pred_boxes'][q],truth).diag()
            net=((overlaps[:,None]>=thresh).int()-(best[valid,None]>=thresh).int()).sum(1)
            vals.extend([overlaps-best[valid],net.float()])
        records[im]=dict(final=cases)
        stats.append(torch.stack(vals,1))
    x=torch.cat(stats)
    assert len(x)==19241 and len(records)==548
    groups={}
    for name,mask in [('tiny',x[:,0]>0),('other',x[:,0]==0)]:
        y=x[mask]
        groups[name]=dict(n=len(y),truth_tiny=int(y[:,1].sum()),
                          coordinate_iou=float(y[:,2].mean()),coordinate_net=int(y[:,3].sum()),
                          joint_iou=float(y[:,4].mean()),joint_net=int(y[:,5].sum()))
    print(count,groups,flush=True)
    metrics={k:evaluate(records,coco,k) for k in cases}
    delta={k:[100*(a-b) for a,b in zip(values,meta['expected_metrics'])] for k,values in metrics.items()}
    print('delta',{k:[round(v,6) for v in vals[:4]] for k,vals in delta.items()})
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(sources=[str(ROOT),str(CACHE)],
        method='sqrt(coarse area) < 8 input pixels. Control uses equally many slots per image shuffled '
               'with seed 0. Cached predictions only, omits changes to other queries. No GT for masks.',
        groups=groups,eligible=count,images=len(records),delta_points=delta,metrics=metrics),indent=2)+'\n')


if __name__=='__main__':
    main()
