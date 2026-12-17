"""Which potential C duplicate relations are excluded by the two original agreement conditions?"""
from pathlib import Path
import json
from collections import Counter
import torch
from c_static_precision_20261217 import CACHE,NATIVE,SOURCE,iou_by_slot,_iou


def groups(p,old):
    logits=p['logits'][old]
    base=p['base_logits'][old]
    c=logits.argmax(1)
    native=base.argmax(1)
    strength=base[torch.arange(len(old)),c]
    overlap=(_iou(p['boxes'][old],p['boxes'][old])>=.5).tril(-1)
    same=c[:,None]==c[None,:]
    confirmed=overlap&same&(strength[:,None]<strength[None,:])
    leaders=~confirmed.any(1)
    usual=(confirmed&leaders[None,:]).any(1)
    reverse=(overlap&same&leaders[None,:]).any(1)&~usual&leaders
    native_only=(overlap&~same&(native[:,None]==native[None,:])&leaders[None,:]
                 &(base.amax(1)[:,None]<base.amax(1)[None,:])).any(1)&~usual&leaders&~reverse
    return dict(usual=usual,disagree_order=reverse,same_native_different_c=native_only)


def main():
    rows,refs=[torch.load(f,map_location='cpu',weights_only=False)['images'] for f in (NATIVE,CACHE)]
    static=torch.load(SOURCE/'records.pt',map_location='cpu',weights_only=False)['static']
    report={}
    for im,row in rows.items():
        old=static[im]['original']
        active=old!=static[im]['selected']
        p=row['pool']
        valid=groups(p,old)
        valid['static']=active
        valid['unspent']=valid['usual']&~active
        ref=refs[im]
        mat=iou_by_slot(ref['final']['original'],ref)
        for key,sel in valid.items():
            r=report.setdefault(key,Counter())
            r['n']+=int(sel.sum())
            r['matched']+=int(torch.isin(old[sel],row['matched_pool_local']).sum())
            r['last100']+=int(sel[200:].sum())
            for th in (.5,.75):
                hit=(mat>=th)&((mat>=th).sum(0)==1)
                r[f'unique_{th}']+=int(hit[sel].any(1).sum())
                r[f'small_{th}']+=int((hit[sel]&ref['gt_small']).any(1).sum())
                r[f'last100_unique_{th}']+=int(hit[200:][sel[200:]].any(1).sum())
    print(report)
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
