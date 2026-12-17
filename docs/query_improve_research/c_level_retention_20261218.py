"""Fixed-budget fate of old high-quality C slots and concentration across 25052 splits."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from c_static_precision_20261217 import CACHE, NATIVE, iou_by_slot, leader_graph, _iou
from c_residual_competition_20261218 import SOURCE


def main():
    native,original=[torch.load(p,map_location='cpu',weights_only=False)['images'] for p in (NATIVE,CACHE)]
    new=torch.load(SOURCE/'records.pt',map_location='cpu',weights_only=False)['level']
    assert original.keys()==native.keys()==new.keys() and len(new)==548
    half=set(np.random.default_rng(0).permutation(sorted(new))[:274].tolist())
    report={}
    for im,r in original.items():
        row=new[im]
        p=native[im]['pool']
        old=row['original']
        dropped=old!=row['selected']
        assert torch.equal(old,r['selected_local'])
        pre=iou_by_slot(r['final']['original'],r)
        post=iou_by_slot(row,r)
        a,q=pre.max(0)
        b,s=post.max(0)
        full=_iou(row['pred_boxes'],r['gt_boxes'])
        cls=p['logits'][old].argmax(1)
        base=p['base_logits'][old].argmax(1)
        boss=leader_graph(p['boxes'],p['base_logits'],p['logits'],old).int().argmax(1)
        disagree=cls!=base
        geom=_iou(p['boxes'][old],p['boxes'][old])
        other=((geom>=.5)&(cls[:,None]!=cls[None,:])).any(1)
        split='A' if im in half else 'B'
        for key,mask in [('all',a>=0),('small',r['gt_small'])]+[
                (f'class_{int(k)}',r['gt_labels']==k) for k in r['gt_labels'].unique()]:
            st=report.setdefault(split+'_'+key,Counter())
            gain=mask&(a<.75)&(b>=.75)
            loss=mask&(a>=.75)&(b<.75)
            st.update(dict(gt=int(mask.sum()),gained=int(gain.sum()),lost=int(loss.sum()),
                new_best=int((gain&dropped[s]).sum()),net=int(gain.sum()-loss.sum()),
                displaced=int((loss&dropped[q]).sum()),retained=int((loss&~dropped[q]).sum()),
                still_geometric=int((loss&(full.amax(0)>=.75)).sum()),covered50=int((loss&(b>=.5)).sum()),
                old_c_diff_gt=int((loss&dropped[q]&(cls[q]!=r['gt_labels'])).sum()),
                leader_handoff=int((loss&dropped[q]&(boss[q]==s)&(b>=.5)).sum())))
        for group,mask in [('all',dropped),('label_change',dropped&disagree),('cross_class',dropped&other),
                           ('leader_diff',dropped&(base!=base[boss]))]:
            st=report.setdefault('slots_'+group,Counter())
            hits=(pre>=.75)&(post.amax(0)<.75)
            st.update(dict(slots=int(mask.sum()),lost75=int(hits[mask].any(1).sum()),
                           small_lost75=int((hits[mask]&r['gt_small']).any(1).sum())))
    for name,v in report.items():
        if 'class_' not in name or name in ('A_class_6','B_class_6','B_class_2','B_class_9'):
            print(name,dict(v))
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(groups=report,
        method='Same 274/274 split as c_level_split. First tables count GT with same-class highest IoU '
               'within Top300 and 100 per class, no COCO rematching. Slots may have more than one hit.'),
        indent=2)+'\n')


if __name__=='__main__':
    main()
