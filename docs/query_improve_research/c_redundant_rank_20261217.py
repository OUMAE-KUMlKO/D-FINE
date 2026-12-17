"""Same rank, same image and class paired comparison. Final uniqueness and initial matches."""
from collections import defaultdict
from pathlib import Path
import json
import torch
from c_reference_response_20261217 import CACHE, budget_matrix
from tools.c_precision_challenge import NATIVE
from tools.evaluate_c_redundant_slots import plans


def pairs(mask,cls,boxes):
    # Exact class, sqrt area octave and same 10-rank block. Greedy disjoint closest ranks.
    rank=torch.arange(len(mask))
    size=(boxes[:,2:].prod(1).sqrt()*640).clamp_min(1).log2().floor()
    ok=(mask[:,None]&~mask[None,:]&(cls[:,None]==cls[None,:])&
        (size[:,None]==size[None,:])&(rank[:,None]//10==rank[None,:]//10))
    src,dst=torch.where(ok)
    seen=set()
    for i,j in torch.stack((src,dst),1)[(src-dst).abs().argsort(stable=True)].tolist():
        if i not in seen and j not in seen:
            seen.update((i,j))
            yield i,j


def main():
    a,b=[torch.load(path,map_location='cpu',weights_only=False)['images'] for path in (NATIVE,CACHE)]
    rows=[]
    for im,row in a.items():
        p,ref=row['pool'],b[im]
        old=ref['selected_local']
        dup=plans(p['boxes'],ref['coarse_boxes_geometry'],p['base_logits'],p['logits'],old)['duplicate_novel']!=old
        indexes=torch.tensor(list(pairs(dup,p['logits'][old].argmax(1),p['boxes'][old])))
        if not len(indexes):
            continue
        gt,labels,small=ref['gt_boxes'],ref['gt_labels'],ref['gt_small']
        final=ref['final']['original']
        top=final['top300_indices']
        budget=budget_matrix(final['pred_boxes'],top,10,gt,labels)
        useful=torch.zeros(300,len(gt))
        useful.scatter_reduce_(0,(top//10)[:,None].expand_as(budget),budget,reduce='amax')
        data=[torch.arange(300),torch.isin(old,row['matched_pool_local']),p['logits'][old].amax(1)]
        for tau in (.5,.75):
            pos=useful>=tau
            unique=pos&(pos.sum(0)==1)
            data.extend([unique.any(1),(unique&small).any(1)])
        rows.append(torch.stack(data,1)[indexes])
    x=torch.cat(rows)
    res={}
    for key,z in [('all',x),('1to100',x[x[:,0,0]<100]),('101to200',x[(x[:,0,0]>=100)&(x[:,0,0]<200)]),
                  ('201to300',x[x[:,0,0]>=200])]:
        res[key]=dict(pairs=len(z),mean_rank=(z[:,:,0]+1).mean(0).tolist(),
            mean_logit=z[:,:,2].mean(0).tolist(),matched=z[:,:,1].sum(0).int().tolist(),
            unique50=z[:,:,3].sum(0).int().tolist(),small50=z[:,:,4].sum(0).int().tolist(),
            unique75=z[:,:,5].sum(0).int().tolist(),small75=z[:,:,6].sum(0).int().tolist())
        print(key,res[key])
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(method='[duplicate, other] one-to-one '
        'within same image, C class, rank decile of ten slots and floor(log2(sqrt area in input pixels)). '
        'Unique by slot in native final top300 and per-class top100, one count at most per candidate.',
        groups=res),indent=2)+'\n')


if __name__=='__main__':
    main()
