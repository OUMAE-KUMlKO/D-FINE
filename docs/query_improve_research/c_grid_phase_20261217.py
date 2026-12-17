"""Screen for a repeatable dependence of small-object edge residuals on feature-grid phase."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.c_precision_challenge import budget_matrix
from c_reference_response_20261217 import CACHE, edges


def profile(pos,error,fold,stride):
    # Compare cell means from disjoint image halves. Remove each side's constant bias.
    bin_id=((pos/stride).remainder(1)*8).floor().long().clamp_max(7)
    profiles=[]
    ns=[]
    for half in (0,1):
        keep=fold==half
        ix=bin_id[keep].T
        r=error[keep].T
        r=r-r.mean(1,keepdim=True)
        hist=torch.zeros(4,8,dtype=torch.double)
        n=hist.scatter_add(1,ix,torch.ones_like(r))
        ns.append(int(n.min()))
        profiles.append(hist.scatter_add(1,ix,r)/n.clamp_min(1))
    a,b=profiles
    return dict(min_bin=min(ns),rms_fold0=float(a.square().mean().sqrt()),
                rms_fold1=float(b.square().mean().sqrt()),
                repeated_variance=float((a*b).mean()),agreement=float(torch.nn.functional.cosine_similarity(
                    a.flatten(),b.flatten(),dim=0)),means=[a.tolist(),b.tolist()])


def main():
    cache=torch.load(CACHE,map_location='cpu',weights_only=False)['images']
    rows=[]
    for j,(im,row) in enumerate(sorted(cache.items())):
        pred=row['final']['original']
        top=pred['top300_indices']
        best,where=budget_matrix(pred['pred_boxes'],top,10,row['gt_boxes'],row['gt_labels']).max(0)
        valid=(best>=.5)&row['gt_small']
        q=(top//10)[where[valid]]
        idx=row['selected_local'][q]
        initial=edges(row['coarse_boxes_original'][idx])
        terminal=edges(pred['pred_boxes'][q])
        target=edges(row['gt_boxes'][valid])
        rows.append((initial,terminal,target,torch.full((len(q),),j%2)))
    initial,terminal,target,fold=[torch.cat(k).double() for k in zip(*rows)]
    assert len(fold)==19241
    result={}
    for kind,pos,err in [('initial_to_initial',initial,target-initial),('initial_to_terminal',initial,target-terminal),
                          ('terminal_to_terminal',terminal,target-terminal)]:
        result[kind]={}
        for stride in (4,8,16):
            vals=profile(pos,err,fold,stride)
            result[kind][stride]=vals
            print(kind,stride,vals['min_bin'],*[round(vals[k],6) for k in
                ('rms_fold0','rms_fold1','repeated_variance','agreement')])
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(images=len(cache),n=len(fold),
        protocol='Original best same-class budgeted slot for small GT at IoU>=.5, eight equal phase bins per side, alternating sorted image IDs. Center each side in each half. Terminal position only for diagnosis. No fitted deployment rule.',
        results=result),indent=2)+'\n')


if __name__=='__main__':
    main()
