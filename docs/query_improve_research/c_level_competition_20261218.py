"""Check exchange opportunity at fixed per-leader, per-image removal counts."""
import json
from pathlib import Path
from collections import Counter
import torch
from c_static_precision_20261217 import CACHE, NATIVE, SOURCE, leader_graph, iou_by_slot
from c_static_anchor_roles_20261217 import geometry


def main():
    rows,refs=[torch.load(f,map_location='cpu',weights_only=False)['images'] for f in (NATIVE,CACHE)]
    static=torch.load(SOURCE/'records.pt',map_location='cpu',weights_only=False)['static']
    info={}
    for im,row in rows.items():
        p=row['pool']
        pred=static[im]
        old=pred['original']
        active=old!=pred['selected']
        graph=leader_graph(p['boxes'],p['base_logits'],p['logits'],old)
        eligible=graph.any(1)
        boss=graph.int().argmax(1)
        _,stride=geometry(p['ids'][old])
        cross=stride!=stride[boss]
        overlaps=iou_by_slot(refs[im]['final']['original'],refs[im])
        for code,index in [('leader',boss),('image',boss*0)]:
            for direction in ('cross','same'):
                desc=info.setdefault(code+'_'+direction,Counter())
                promote=(~cross if direction=='cross' else cross)
                restore=active&promote
                instead=(~active)&eligible&~promote
                per_group=torch.minimum(torch.bincount(index[restore],minlength=300),
                                        torch.bincount(index[instead],minlength=300))
                desc['changed']+=int(per_group.sum())
                desc['images']+=int(per_group.any())
                for key,mask in [('restore',restore),('instead',instead)]:
                    subset=mask&(per_group[index]>0)
                    unique=(overlaps[subset]>=.75)&(overlaps[~subset].amax(0)<.75)
                    desc[key]+=int(subset.sum())
                    desc[key+'_75']+=int(unique.any(1).sum())
                    desc[key+'_75small']+=int((unique&refs[im]['gt_small']).any(1).sum())
    print(info)
    Path(__file__).with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    main()
