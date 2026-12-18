"""Check remaining competition potential with a retained, distinct second supporter."""
from pathlib import Path
from collections import Counter
import json
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c_residual_competition_20261218 import CACHE,NATIVE,SOURCE,_iou,iou_by_slot,geometry
from tools.c_level_query_prior import query_features,load_query_prior


def extra(p,old,selected):
    top,cls=p['logits'].max(1)
    order=top.argsort(descending=True,stable=True)
    assert torch.equal(order[:len(old)],old)
    base=p['base_logits'][order,cls[order]]
    n=len(old)
    graph=((_iou(p['boxes'][order],p['boxes'][old])>=.5)&(cls[order,None]==cls[None,old])
           &(base[:,None]<base[None,:n])).tril(-1)
    graph=graph&~graph[:n].any(1)[None,:]
    prob=top[order].sigmoid()
    covered,owner=(graph*prob[None,:n]).max(1)
    utility=prob*(1-covered)
    candidates=torch.where((old==selected)&(covered[:n]>0))[0]
    rest=torch.where(~torch.isin(order[n:],selected))[0]+n
    rest=rest[utility[rest].argsort(descending=True,stable=True)]
    level=geometry(p['ids'][old])[1]
    out={}
    for mode in ('any','cross','same'):
        valid=candidates
        if mode!='any':
            cross=level[candidates]!=level[owner[candidates]]
            valid=candidates[cross if mode=='cross' else ~cross]
        witness=torch.full_like(old,n)
        witness.scatter_reduce_(0,owner[valid],valid,reduce='amin')
        confirmed=witness[owner[candidates]]<candidates
        # Exclude existing discounted-score inversions, already diagnosed in 25052.
        slots=candidates[confirmed & (utility[candidates]>=utility[rest[0]])]
        second=witness[owner[slots]]
        newscore=utility[slots]*(1-prob[second])
        ix=newscore.argsort(stable=True)
        incoming=rest[:len(ix)]
        use=newscore[ix]<utility[incoming]
        drop,add=slots[ix[use]],order[incoming[use]]
        assert not torch.isin(witness[owner[drop]],drop).any()
        out[mode]=(drop,add)
    return out


def main():
    pools,refs=[torch.load(p,map_location='cpu',weights_only=False)['images'] for p in (NATIVE,CACHE)]
    level=torch.load(SOURCE/'records.pt',map_location='cpu',weights_only=False)['level']
    totals={}
    w=load_query_prior('cpu')
    for im,rec in level.items():
        p=pools[im]['pool']
        r=refs[im]
        old,cur=rec['original'],rec['selected']
        inp={k:p[k][None] for k in ('ids','base_logits','boxes')}
        delta=query_features(dict(inp,selected_local=cur[None]))[0]@w
        z=rec['pred_logits']+delta[:,None]
        actual=iou_by_slot(dict(rec,top300_indices=z.sigmoid().flatten().topk(300).indices),r)
        valid=r['gt_small']
        original=_iou(p['boxes'],r['gt_boxes'])*(p['logits'].argmax(1)[:,None]==r['gt_labels'][None,:])
        for mode,(drop,add) in extra(p,old,cur).items():
            st=totals.setdefault(mode,Counter())
            st.update(slots=len(drop),images=int(len(drop)>0))
            if not len(drop):
                continue
            chosen=cur.clone()
            chosen[drop]=add
            keep=chosen==cur
            before=original[cur].amax(0)
            after=original[chosen].amax(0)
            for t in (.5,.75):
                lost=(actual.amax(0)>=t)&(actual[keep].amax(0)<t)
                st[f'lost_{t}']+=int(lost.sum())
                st[f'lost_small_{t}']+=int((lost&valid).sum())
                st[f'initial_gain_{t}']+=int(((before<t)&(after>=t)&valid).sum())
                st[f'initial_loss_{t}']+=int(((before>=t)&(after<t)&valid).sum())
    print(totals)
    Path(__file__).with_suffix('.json').write_text(json.dumps(totals,indent=2)+'\n')


if __name__=='__main__':
    main()
