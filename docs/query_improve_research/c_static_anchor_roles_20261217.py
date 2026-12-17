"""Check within-pair ownership by encoder anchor versus independent predicted edge movement."""
import json
from pathlib import Path
import torch
from c_static_precision_20261217 import CACHE, NATIVE, SOURCE, leader_graph, iou_by_slot
from c_reference_response_20261217 import edges


def geometry(ids):
    shift=(ids>=6400).long()*6400+(ids>=8000).long()*1600
    grid=80//(1+(ids>=6400).long()+2*(ids>=8000).long())
    pos=ids-shift
    return (torch.stack((pos%grid,pos//grid),1)+.5)/grid[:,None],640/grid


def main():
    rows,refs=[torch.load(f,map_location='cpu',weights_only=False)['images'] for f in (NATIVE,CACHE)]
    predictions=torch.load(SOURCE/'records.pt',map_location='cpu',weights_only=False)['static']
    acc=[]
    for im,ref in refs.items():
        p=rows[im]['pool']
        post=predictions[im]
        old=post['original']
        dropped=old!=post['selected']
        loc=torch.where(dropped)[0]
        graph=leader_graph(p['boxes'],p['base_logits'],p['logits'],old)
        owner=graph.int().argmax(1)[loc]
        xy,stride=geometry(p['ids'][old])
        boxes=p['boxes'][old]
        anchor=(xy-boxes[:,:2])*640
        offset=anchor.norm(dim=1)
        relative=(anchor/(boxes[:,2:]*640)).norm(dim=1)
        motion=(edges(ref['coarse_boxes_geometry'][old])-edges(boxes)).abs().mean(1)
        prev=iou_by_slot(ref['final']['original'],ref)
        after=iou_by_slot(post,ref)
        high=prev[loc]>=.75
        unique=high&(prev[~dropped].amax(0)<.75)
        lost=unique&(after.amax(0)<.75)
        low=(prev[loc]>=.5)&(prev[~dropped].amax(0)<.5)&(after.amax(0)<.5)
        same=(stride[loc]==stride[owner])
        vals=[same,offset[loc]<offset[owner],relative[loc]<relative[owner],motion[loc]<motion[owner],
              unique.any(1),lost.any(1),(lost&ref['gt_small']).any(1),low.any(1),loc,offset[loc],offset[owner]]
        acc.append(torch.stack(vals,1))
    x=torch.cat(acc)
    assert len(x)==17882
    report={}
    for key,mask in [('all',x[:,0]>=0),('same_level',x[:,0]>0),('cross_level',x[:,0]==0),
                     ('closer',x[:,1]>0),('farther',x[:,1]==0),('norm_closer',x[:,2]>0),
                     ('norm_farther',x[:,2]==0),('less_motion',x[:,3]>0),('more_motion',x[:,3]==0)]:
        y=x[mask]
        report[key]=dict(n=len(y),old_unique75=int(y[:,4].sum()),lost75=int(y[:,5].sum()),
                         lost75small=int(y[:,6].sum()),lost50=int(y[:,7].sum()),mean_rank=float(y[:,8].mean()+1))
        print(key,report[key])
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(groups=report,
        unit='25047 dropped slot with hit that no retained query had before removal, lost after real pass. '
             'Several slots can hit one GT. Closer means less own anchor to own coarse-center distance.'),
        indent=2)+'\n')


if __name__=='__main__':
    main()
