"""Characterize 25045 coarse outgoing members under the original prediction budget."""
from pathlib import Path
import json
import torch
from c_reference_response_20261217 import CACHE, budget_matrix
from tools.c_precision_challenge import NATIVE
from tools.evaluate_c_redundant_slots import allocate, _iou


def leader_graph(boxes,native,logits,old):
    cls=logits[old].argmax(1)
    strength=native[old,cls]
    edges=((_iou(boxes[old],boxes[old])>=.5)&(cls[:,None]==cls[None,:])
           &(strength[:,None]<strength[None,:])).tril(-1)
    return edges&~edges.any(1)[None,:]


def main():
    a,b=[torch.load(path,map_location='cpu',weights_only=False)['images'] for path in (NATIVE,CACHE)]
    chunks=[]
    for im,row in a.items():
        p,ref=row['pool'],b[im]
        old=ref['selected_local']
        new=allocate(p['boxes'],ref['coarse_boxes_geometry'],p['base_logits'],p['logits'],old)['coarse']
        dropped=old!=new
        if not dropped.any():
            continue
        edge=leader_graph(p['boxes'],p['base_logits'],p['logits'],old)
        assert edge[dropped].any(1).all()
        boss=edge.int().argmax(1)
        count=torch.bincount(boss[edge.any(1)],minlength=len(old))
        kept=torch.bincount(boss[edge.any(1)&~dropped],minlength=len(old))
        first=torch.full_like(old,len(old))
        pos=torch.where(edge.any(1))[0]
        first.scatter_reduce_(0,boss[pos],pos,reduce='amin')
        slot=torch.where(dropped)[0]
        owner=boss[slot]
        ids=p['ids'][old]
        level=(ids>=6400).int()+(ids>=8000).int()
        gt,labels,small=ref['gt_boxes'],ref['gt_labels'],ref['gt_small']
        final=ref['final']['original']
        top=final['top300_indices']
        budget=budget_matrix(final['pred_boxes'],top,10,gt,labels)
        useful=torch.zeros(len(old),len(gt))
        useful.scatter_reduce_(0,(top//10)[:,None].expand_as(budget),budget,reduce='amax')
        iou=_iou(p['boxes'][old],gt)
        vals=[slot,slot==first[owner],level[slot]!=level[owner],count[owner],kept[owner],
              torch.isin(old[slot],row['matched_pool_local'])]
        for tau in (.5,.75):
            unique=(useful[slot]>=tau)&(useful[~dropped].amax(0)<tau)
            vals.extend([unique.any(1),(unique&small).any(1)])
        vals.append(((iou[slot]>=.75)&(iou[~dropped].amax(0)<.75)&small).any(1))
        chunks.append(torch.stack(vals,1).long())
    x=torch.cat(chunks)
    assert len(x)==17882
    groups={}
    for key,mask in [('all',x[:,0]>=0),('first',x[:,1]==1),('later',x[:,1]==0),
                     ('cross_level',x[:,2]==1),('same_level',x[:,2]==0),
                     ('no_backup',x[:,4]==0),('has_backup',x[:,4]>0),
                     ('only_backup',x[:,3]==1),('multiple',x[:,3]>1),
                     ('top100',x[:,0]<100),('middle',(x[:,0]>=100)&(x[:,0]<200)),('last',x[:,0]>=200)]:
        z=x[mask]
        out=dict(n=len(z),matched=int(z[:,5].sum()),final50=int(z[:,6].sum()),small50=int(z[:,7].sum()),
                 final75=int(z[:,8].sum()),small75=int(z[:,9].sum()),coarse75_small=int(z[:,10].sum()))
        print(key,out)
        groups[key]=out
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(groups=groups,
        unit='Dropped slot with an original hit not covered by any retained slot. Multiple outgoing slots '
             'can hit the same target. First backup is highest C score among dependents of same leader.'),
        indent=2)+'\n')


if __name__=='__main__':
    main()
