"""Check whether the two old C geometry estimates agree on each outgoing side."""
from pathlib import Path
import json
import torch
from c_static_precision_20261217 import CACHE, NATIVE, SOURCE, leader_graph, iou_by_slot
from c_reference_response_20261217 import edges


def choose(a,b,ca,cb):
    # For a single pair use a donor side only if both independent box refinements prefer it.
    return ((ca-b).abs()<(ca-a).abs())&((cb-b).abs()<(cb-a).abs())


def main():
    a,b=[torch.load(f,map_location='cpu',weights_only=False)['images'] for f in (NATIVE,CACHE)]
    static=torch.load(SOURCE/'records.pt',map_location='cpu',weights_only=False)['static']
    acc=[]
    pairs=actions=0
    for im,ref in b.items():
        pred=static[im]
        old=pred['original']
        dropped=old!=pred['selected']
        p=a[im]['pool']
        graph=leader_graph(p['boxes'],p['base_logits'],p['logits'],old)
        boss=graph.int().argmax(1)
        first=torch.full_like(boss,len(old))
        slots=torch.where(dropped)[0]
        first.scatter_reduce_(0,boss[slots],slots,reduce='amin')
        keep=first<len(old)
        pairs+=int(keep.sum())
        donor=first.clamp_max(len(old)-1)
        orig,shift=[edges(ref[k][old]) for k in ('coarse_boxes_original','coarse_boxes_geometry')]
        gate=choose(orig,orig[donor],shift,shift[donor])&keep[:,None]
        actions+=int(gate.sum())
        post=iou_by_slot(pred,ref)
        best,q=post.max(0)
        prev,before=iou_by_slot(ref['final']['original'],ref).max(0)
        valid=(best>=.5)&keep[q]
        q=q[valid]
        gt=edges(ref['gt_boxes'][valid])
        small=ref['gt_small'][valid]
        goal=(prev[valid]>=.75)&(best[valid]<.75)&dropped[before[valid]]
        aa=orig[q]
        bb=orig[donor[q]]
        delta=(bb-gt).abs()-(aa-gt).abs()
        response=gt-edges(pred['pred_boxes'][q])
        acc.append((small,goal,gate[q],delta,(bb-aa),response,first[q]==before[valid]))
    small,goal,gate,delta,motion,response,correct=[torch.cat(v) for v in zip(*acc)]
    report={}
    for key,mask in [('all',torch.ones_like(small)),('small',small),('lost75_small',goal&small)]:
        report[key]=dict(n=int(mask.sum()),donor_old_best=int((mask&correct).sum()))
        for mode,action in [('all',torch.ones_like(gate)),('agree',gate),('oracle',delta<0)]:
            active=mask[:,None]&action
            x=motion[active]
            y=response[active]
            report[key][mode]=dict(edges=int(active.sum()),initial_mae_delta=float(delta[active].sum()/mask.sum()/4),
                better=int((delta[active]<0).sum()),worse=int((delta[active]>0).sum()),
                toward_final_error=float((x*y).sum()/x.square().sum()),desired_dot=float((x*y).sum()))
        print(key,report[key])
    print(pairs,actions)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(groups=report,pairs=pairs,edges=actions,
        method='One highest C removed donor for each retained leader. Masks use the two frozen 24963 '
               'predictions. Oracle uses GT per side only for diagnosis. MAE in input pixels on fixed '
               'best static same-class slot with IoU >= .5. No new decoder pass.'),indent=2)+'\n')


if __name__=='__main__':
    main()
