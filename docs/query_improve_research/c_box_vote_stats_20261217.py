"""Fixed-cache test of GT-free C reference voting before any decoder intervention."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.c_box_vote import vote
from tools.c_precision_challenge import NATIVE, QUALIFIED, budget_matrix


def aligned_iou(a,b):
    a0,a1 = a[:,:2]-a[:,2:]/2, a[:,:2]+a[:,2:]/2
    b0,b1 = b[:,:2]-b[:,2:]/2, b[:,:2]+b[:,2:]/2
    intersection = (torch.minimum(a1,b1)-torch.maximum(a0,b0)).clamp_min(0).prod(-1)
    return intersection/(a[:,2:].prod(-1)+b[:,2:].prod(-1)-intersection).clamp_min(1e-9)


def main():
    baseline, cache = [torch.load(p,map_location='cpu',weights_only=False)['images'] for p in (NATIVE,QUALIFIED)]
    assert len(cache)==548 and cache.keys()==baseline.keys()
    stats={k:[] for k in ('selected_hungarian_small','selected_hungarian_large_and_medium',
                              'detected_small','imprecise_small','precise_small')}
    support = []
    ids=sorted(cache)
    for start in range(0,len(ids),8):
        batch=ids[start:start+8]
        pool={k:torch.stack([baseline[i]['pool'][k] for i in batch]) for k in ('boxes','logits','base_logits')}
        s=torch.stack([baseline[i]['modes']['original']['selected_local'] for i in batch])
        refs=[pool['boxes'].gather(1,s[...,None].expand(-1,-1,4))]
        for key in ('base_logits','logits'):
            ref,count=vote(pool['boxes'],pool['logits'],pool[key],s)
            refs.append(ref)
        support.append(count)
        for j,i in enumerate(batch):
            a,b = baseline[i],cache[i]
            assert torch.equal(b['selected_original'],s[j]) and torch.equal(b['pool_ids'],a['pool']['ids'])
            assert torch.equal(a['gt_boxes'],b['gt_boxes']) and torch.equal(a['gt_labels'],b['gt_labels'])
            gt,small = a['gt_boxes'],b['gt_small']
            def record(name,q,g):
                original = refs[0][j,q]
                final = b['final']['original']['pred_boxes'][q]
                truth = gt[g]
                quality = [aligned_iou(ref[j,q],truth) for ref in refs]
                # Positive dot product means initial movement points along the remaining final error.
                def edge(x):
                    return torch.cat((x[:,:2]-x[:,2:]/2,x[:,:2]+x[:,2:]/2),1)*640
                residual = edge(truth)-edge(final)
                step = edge(refs[2][j,q])-edge(original)
                stats[name].append(torch.stack(quality+[count[j,q].float(),(residual*step).mean(-1),
                                                          step.square().mean(-1)],-1))
            pos=torch.full((1200,),-1,dtype=torch.long)
            pos[s[j]]=torch.arange(300)
            q,g=pos[a['matched_pool_local']],a['matched_gt']
            for k,mask in [('selected_hungarian_small',small[g]),('selected_hungarian_large_and_medium',~small[g])]:
                valid=(q>=0)&mask
                record(k,q[valid],g[valid])
            top=b['final']['original']['top300_indices']
            best,idx=budget_matrix(b['final']['original']['pred_boxes'],top,10,gt,a['gt_labels']).max(0)
            for k,mask in [('detected_small',best>=.5),('imprecise_small',(best>=.5)&(best<.75)),
                           ('precise_small',best>=.75)]:
                valid=small&mask
                record(k,(top//10)[idx[valid]],torch.where(valid)[0])
    report=dict(order=['original','native','boundary'],images=len(cache),
                supported_queries=int((torch.cat(support)>0).sum()),groups={})
    for name,parts in stats.items():
        values=torch.cat(parts).double()
        ious=values[:,:3]
        report['groups'][name]=dict(n=len(values), supported=int((values[:,3]>0).sum()),
            iou=ious.mean(0).tolist(),at50=(ious>=.5).sum(0).tolist(),at75=(ious>=.75).sum(0).tolist(),
            boundary_motion_dot_final_error=float(values[:,4].mean()),boundary_motion_mse=float(values[:,5].mean()))
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    main()
