"""Look for rank inversions after the level-aware removal decision."""
from pathlib import Path
import json
from collections import Counter
import torch
from c_static_precision_20261217 import CACHE, NATIVE, iou_by_slot, _iou
from c_static_anchor_roles_20261217 import geometry
SOURCE=Path('/cluster/home/zzy/D-FINE/output/c_level_competition_20261218/results')


def offers(p,old,current):
    score,cls=p['logits'].max(1)
    order=score.argsort(descending=True,stable=True)
    assert torch.equal(order[:len(old)],old)
    native=p['base_logits'][order,cls[order]]
    n=len(old)
    edges=((_iou(p['boxes'][order],p['boxes'][old])>=.5)&(cls[order,None]==cls[None,old])
           &(native[:,None]<native[None,:n])).tril(-1)
    edges=edges&~edges[:n].any(1)[None,:]
    prob=score[order].sigmoid()
    coverage,leader=(edges*prob[None,:n]).max(1)
    utility=prob*(1-coverage)
    movable=torch.where((old==current)&(coverage[:n]>0))[0]
    movable=movable[utility[movable].argsort(stable=True)]
    rest=torch.where(~torch.isin(order[n:],current))[0]+n
    rest=rest[utility[rest].argsort(descending=True,stable=True)][:len(movable)]
    use=utility[movable]<utility[rest]
    return movable[use],order[rest[use]],leader[movable[use]]


def main():
    rows,refs=[torch.load(f,map_location='cpu',weights_only=False)['images'] for f in (NATIVE,CACHE)]
    level=torch.load(SOURCE/'records.pt',map_location='cpu',weights_only=False)['level']
    groups={}
    for im,ref in refs.items():
        p=rows[im]['pool']
        record=level[im]
        old,now=record['original'],record['selected']
        outgoing,incoming,boss=offers(p,old,now)
        mat=iou_by_slot(record,ref)
        stride=geometry(p['ids'][old])[1]
        cross=stride[outgoing]!=stride[boss]
        orig=_iou(p['boxes'],ref['gt_boxes'])
        for name,mask in [('all',cross|~cross),('cross',cross),('same',~cross)]:
            st=groups.setdefault(name,Counter())
            drop=outgoing[mask]
            changed=now.clone()
            changed[drop]=incoming[:len(drop)]
            st['n']+=len(drop)
            st['images']+=int(len(drop)>0)
            keep=now==changed
            before=orig[now].amax(0)
            after=orig[changed].amax(0)
            small=ref['gt_small']
            for t in (.5,.75):
                lost=(mat.amax(0)>=t)&(mat[keep].amax(0)<t)
                st[f'lost_{t}']+=int(lost.sum())
                st[f'lost_small_{t}']+=int((lost&small).sum())
                st[f'coarse_gain_small_{t}']+=int(((after>=t)&(before<t)&small).sum())
                st[f'coarse_loss_small_{t}']+=int(((after<t)&(before>=t)&small).sum())
    print(groups)
    Path(__file__).with_suffix('.json').write_text(json.dumps(groups,indent=2)+'\n')


if __name__=='__main__':
    main()
