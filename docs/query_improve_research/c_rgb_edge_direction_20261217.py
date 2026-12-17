"""Diagnostic of input-image contrast as an independent indicator of a good C box change."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
import yaml
from faster_coco_eval import COCO
from c_reference_gate_replay_20261217 import CACHE, _iou, evaluate


def contrast(image, boxes):
    # Side order L,R,T,B. Use the same five mid-bin centers for the two orientations.
    cx,cy,w,h=boxes.unbind(-1)
    mid=torch.stack((torch.stack((cx-w/2,cy),-1),torch.stack((cx+w/2,cy),-1),
                     torch.stack((cx,cy-h/2),-1),torch.stack((cx,cy+h/2),-1)),1)
    normal=boxes.new_tensor([[1,0],[1,0],[0,1],[0,1]])
    tangent=normal.flip(-1)
    size=torch.stack((w,h),-1)
    points=mid[:,:,None,:]+(size[:,None,:]*tangent)[:,:,None,:]*boxes.new_tensor([-.4,-.2,0,.2,.4])[:,None]
    directions=torch.stack((normal,tangent),1)/640
    grid=points[:,:,:,None,None,:]+directions[:,None,:,None,:]*boxes.new_tensor([-1,1])[:,None]
    valid=((grid>=.5/640)&(grid<=1-.5/640)).flatten(3).all(-1)
    pixels=F.grid_sample(image[None],grid.reshape(1,len(boxes),-1,2)*2-1,
                         mode='bilinear',align_corners=False,padding_mode='border')
    rgb=pixels.reshape(3,len(boxes),4,5,2,2)
    return (rgb[...,1]-rgb[...,0]).abs().mean(0),valid


def compare(image,before,after):
    values,valid=contrast(image,torch.cat((before,after)))
    old,new=values.chunk(2)
    v0,v1=valid.chunk(2)
    common=v0&v1
    return ((new-old)*common[...,None]).sum(2)/common.sum(2).clamp_min(1)[...,None]


def checks():
    img=torch.zeros(3,640,640)
    img[:,:,320:]=1
    old=torch.tensor([[.615,.5,.2,.2]])
    new=torch.tensor([[.6,.5,.2,.2]])
    d=compare(img,old,new)
    assert d[0,0,0]>.9 and d[0,0,1].abs()<1e-6
    assert torch.equal(compare(img,old,old),torch.zeros_like(d))
    assert torch.allclose(compare(img.transpose(1,2),old[:,[1,0,3,2]],new[:,[1,0,3,2]])[:,2,:],d[:,0,:],atol=1e-6)


def sides(boxes):
    x,y,w,h=boxes.unbind(-1)
    return torch.stack((x-w/2,x+w/2,y-h/2,y+h/2),1)*640


def describe(values):
    y,dn,dt=values.double().T
    result=dict(n=len(y),positive=int((y>0).sum()),mean_change=float(y.mean()))
    for name,x in [('normal',dn),('tangent',dt)]:
        select=x>1e-6
        result[name]=dict(enabled=int(select.sum()),correct_fraction=float((select==(y>0)).double().mean()),
           balanced_accuracy=float((select[y>0].double().mean()+(~select[y<=0]).double().mean())/2),
           contribution_per_item=float((y*select).mean()))
    return result


def main():
    checks()
    cache=torch.load(CACHE,map_location='cpu',weights_only=False)
    conf=yaml.safe_load(Path(cache['initialization']['config']).read_text())['val_dataloader']['dataset']
    coco=COCO(conf['ann_file'])
    original=json.loads(Path(__file__).with_name('c_reference_gate_replay_20261217.json').read_text())['metrics']['original']
    stats={k:[] for k in ('query_all','query_small','side_small_initial','side_small_terminal')}
    counts={'normal':0,'tangent':0}
    data={}
    for im,row in cache['images'].items():
        with Image.open(Path(conf['img_folder'])/coco.imgs[im]['file_name']) as raw:
            resized=raw.convert('RGB').resize((640,640),Image.Resampling.BILINEAR)
            image=torch.from_numpy(np.array(resized)).permute(2,0,1).float()/255
        sel=row['selected_local']
        start,end=[row['coarse_boxes_'+k][sel] for k in ('original','geometry')]
        diff=compare(image,start,end)
        orientation=diff.mean(1)
        a,b=[row['final'][k] for k in ('original','geometry')]
        truth=row['gt_boxes']
        cases={}
        for k,d in zip(counts,orientation.unbind(-1)):
            gate=d>1e-6
            counts[k]+=int(gate.sum())
            mixture={name:torch.where(gate[:,None],b[name],a[name]) for name in ('pred_logits','pred_boxes')}
            mixture['top300_indices']=mixture['pred_logits'].sigmoid().flatten().topk(300).indices
            cases[k]=mixture
        data[im]=dict(final=cases)
        if not len(truth):
            continue
        old,idx=_iou(a['pred_boxes'],truth).max(1)
        valid=old>=.5
        small=valid&row['gt_small'][idx]
        y=_iou(b['pred_boxes'],truth)[torch.arange(len(sel)),idx]-old
        q=torch.cat((y[:,None],orientation),1)
        stats['query_all'].append(q[valid])
        stats['query_small'].append(q[small])
        edges=sides(truth[idx])
        for k,left,right in [('side_small_initial',start,end),('side_small_terminal',a['pred_boxes'],b['pred_boxes'])]:
            gain=(sides(left)-edges).abs()-(sides(right)-edges).abs()
            stats[k].append(torch.cat((gain[...,None],diff),-1)[small].reshape(-1,3))
    report=dict(source=str(CACHE),n=len(data),counts=counts,stats={k:describe(torch.cat(v)) for k,v in stats.items()})
    assert len(data)==548 and report['stats']['query_all']['n']==68395
    report['delta_points']={k:[100*(a-b) for a,b in zip(evaluate(data,coco,k),original)] for k in counts}
    report['method']='Five side points per edge, RGB absolute differences at +/-1 input pixel; mean gain above 1e-6 (FP32 floor). Identical valid points for both positions and directions. Original GT overlap>=.5 for sign analysis only. Mixed cached outputs, not a real gated forward.'
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['stats'],counts,{k:v[:4] for k,v in report['delta_points'].items()})


if __name__=='__main__':
    main()
