"""Trace recovered and lost high-IoU slots at the fixed 25047 deployment budget."""
from collections import Counter
import json
from pathlib import Path

import torch
from c_reference_response_20261217 import CACHE, budget_matrix
from c_competition_roles_20261217 import leader_graph, NATIVE, _iou
from c_static_split_20261217 import SOURCE


def iou_by_slot(pred,row):
    ids=pred['top300_indices']
    mat=budget_matrix(pred['pred_boxes'],ids,10,row['gt_boxes'],row['gt_labels'])
    return mat.new_zeros(mat.shape).scatter_reduce_(0,(ids//10)[:,None].expand_as(mat),mat,reduce='amax')


def main():
    rows,refs=[torch.load(f,map_location='cpu',weights_only=False)['images'] for f in (NATIVE,CACHE)]
    static=torch.load(SOURCE/'records.pt',map_location='cpu',weights_only=False)['static']
    assert len(static)==548 and rows.keys()==refs.keys()==static.keys()
    info={key:Counter() for key in ('all','small')}
    roles=Counter()
    for im,ref in refs.items():
        base=ref['final']['original']
        new=static[im]
        pool=rows[im]['pool']
        old=new['original']
        assert torch.equal(old,ref['selected_local']) and torch.equal(pool['boxes'],ref['coarse_boxes_original'])
        removed=old!=new['selected']
        first,second=[iou_by_slot(p,ref) for p in (base,new)]
        pre,q=first.max(0)
        post,r=second.max(0)
        leader=leader_graph(pool['boxes'],pool['base_logits'],pool['logits'],old)
        boss=leader.int().argmax(1)
        assert leader[removed].any(1).all() and not removed[boss[removed]].any()
        truth=ref['gt_boxes']
        gt=torch.arange(len(truth))
        geom=_iou(new['pred_boxes'],truth)
        before_iou=_iou(pool['boxes'][old],truth)
        for key,valid in [('all',pre>=0),('small',ref['gt_small'])]:
            st=info[key]
            for t in (.5,.75):
                lost=valid&(pre>=t)&(post<t)
                gained=valid&(pre<t)&(post>=t)
                unique=lost&(first[~removed].amax(0)<t)
                st.update({f'gained{t}':int(gained.sum()),f'new_only{t}':int((gained&(second[~removed].amax(0)<t)).sum()),
                    f'lost{t}':int(lost.sum()),f'removed_only{t}':int(unique.sum()),
                    f'retained_old_best{t}':int((lost&~removed[q]).sum()),
                    f'still_geometric{t}':int((lost&(geom.amax(0)>=t)).sum()),
                    f'became_below50_{t}':int((lost&(post<.5)).sum())})
            old_hit=valid&(pre>=.75)&removed[q]
            lost=old_hit&(post<.75)
            follower=boss[q]
            for desc,subset in [('old_removed75',old_hit),('lost_removed75',lost)]:
                for name,mask in [('all',valid),('leader_covers50',second[follower,gt]>=.5),
                                  ('leader_best',(r==follower)&(post>=.5)),
                                  ('same_gt_new50',post>=.5),
                                  ('old_coarse_better',before_iou[q,gt]>before_iou[follower,gt]),
                                  ('old_coarse_precise',before_iou[q,gt]>=.75)]:
                    st[f'{desc}_{name}']+=int((subset&mask).sum())
        small=ref['gt_small']
        lost=small&(pre>=.75)&(post<.75)
        for name,sel in [('removed',lost&removed[q]),('retained',lost&~removed[q])]:
            for cat,c in Counter(ref['gt_labels'][sel].tolist()).items():
                roles[f'{name}_{cat}']+=c
    print(info,roles)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(info=info,classes=roles,images=len(static),
        unit='GT within original and static class-query top300 and top100 per class. Coverage only, '
             'not one-to-one COCO matches. Removed old best and lost all original hits differ.'),
        indent=2)+'\n')


if __name__=='__main__':
    main()
