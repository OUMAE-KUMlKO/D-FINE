"""C 24963: isolated first-layer attention and coordinate effects at fixed identities."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.evaluate_c_reference_gate import (
    CACHE, GEOM, CoarseBoundaryGeometryContext, CoarseBoundaryGeometryHead,
    build_model, evaluate_model, dist_utils, distributed_padding_mask, RecordingLoader,
    write_json, check_frozen_state, snapshot_frozen_state, model_forward, _iou,
)
from tools.evaluate_c_terminal_residual import inverse_sigmoid, edge_coords

MODES=('attention','coordinate')


def decode_bias(original,shifted,mode):
    offset=inverse_sigmoid(shifted.sigmoid())-inverse_sigmoid(original.sigmoid())
    return {'attention':-offset,'coordinate':offset}[mode]


def movement_report(initial,corrected,old,attention,coordinate,joint,truth):
    initial,corrected,old,attention,coordinate,joint,truth=[
        edge_coords(x.double()) for x in (initial,corrected,old,attention,coordinate,joint,truth)]
    dx=corrected-initial
    a,b,c=attention-old,coordinate-old,joint-old
    def rms(x):
        return float(x.square().mean().sqrt())
    def record(d):
        return dict(rms_px=rms(d),projected_response=float((dx*d).sum()/dx.square().sum()),
                    terminal_mae_px=float((truth-old-d).abs().mean()))
    return dict(count=len(dx),input_rms_px=rms(dx),baseline_mae_px=float((truth-old).abs().mean()),
                path_cosine=float((a*b).mean())/(rms(a)*rms(b)),nonadditive_rms_px=rms(c-a-b),
                attention=record(a),coordinate=record(b),joint=record(c))


def matched_rows(cache,records):
    chunks=[]
    for im,ref in cache.items():
        native=ref['final']['original']
        ids=native['top300_indices']
        cat=ids%10
        keep=torch.zeros_like(cat,dtype=torch.bool)
        for label in cat.unique():
            keep[torch.where(cat==label)[0][:100]]=True
        iou=_iou(native['pred_boxes'],ref['gt_boxes'])[ids//10]
        best,index=(iou*((cat[:,None]==ref['gt_labels'])&keep[:,None])).max(0)
        valid=ref['gt_small']&(best>=.5)
        q=(ids//10)[index[valid]]
        pool=ref['selected_local'][q]
        chunks.append(torch.stack([ref['coarse_boxes_original'][pool],ref['coarse_boxes_geometry'][pool],
            native['pred_boxes'][q],records['attention'][im]['pred_boxes'][q],
            records['coordinate'][im]['pred_boxes'][q],ref['final']['geometry']['pred_boxes'][q],
            ref['gt_boxes'][valid]],1))
    values=torch.cat(chunks)
    if len(values)!=19241:
        raise RuntimeError('Unexpected number of original covered small objects')
    return movement_report(*values.unbind(1))


class Paths(CoarseBoundaryGeometryContext):
    def __init__(self,model,head,cache):
        super().__init__(model,head)
        self.cache=cache
        self.mode='off'
        self.targets=None

    def begin(self,mode):
        self.mode=mode
        self.enabled=mode!='off'
        self.records={}
        self.batch=-1

    def _modify_geometry(self,module,args,output):
        super()._modify_geometry(module,args,output)
        self.calls=0
        self.adjustment=None
        if not self.enabled:
            return
        old=output['boxes_unact']
        new=self.output['boxes_unact']
        self.shifted=self.pool['boxes']
        self.pool=self.original_pool
        if self.mode in MODES:
            self.adjustment=decode_bias(old,new,self.mode)
        self.output=dict(output,boxes_unact=old if self.mode=='coordinate' else new)
        return self.output

    def adjust(self,module,args,output):
        self.calls+=1
        self.content=args[0]
        if self.adjustment is not None:
            if self.adjustment.shape!=output.shape:
                raise RuntimeError('Wrong query shape')
            return output+self.adjustment

    def record(self,module,args,output):
        if self.targets is None:
            return
        if self.calls!=1:
            raise RuntimeError('Expected one initial coordinate readout')
        self.batch+=1
        pads=distributed_padding_mask(dist_utils.get_rank(),self.batch,4,8,548,len(self.targets))
        for j,t in enumerate(self.targets):
            if pads[j]:
                continue
            im=int(t['image_id'])
            ref=self.cache[im]
            for now,prior in ((self.pool['ids'][j],'pool_ids'),(self.pool['selected_local'][j],'selected_local'),
                              (self.pool['boxes'][j],'coarse_boxes_original'),(self.shifted[j],'coarse_boxes_geometry')):
                if not torch.equal(now.cpu(),ref[prior]):
                    raise RuntimeError(f'24965 field mismatch: {prior}')
            self.records[im]={k:output[k][j].cpu() for k in ('pred_logits','pred_boxes')}

    def __enter__(self):
        super().__enter__()
        self._handles.extend([self.model.decoder.pre_bbox_head.register_forward_hook(self.adjust),
                              self.model.register_forward_hook(self.record)])
        return self


def check_batch(ctx,model,val,device):
    images,targets=next(iter(val))
    images=images.to(device)
    features={}
    for mode in ('off','joint',*MODES):
        ctx.begin(mode)
        out,_=model_forward(model,images,True)
        features[mode]=ctx.content
        if mode in ('off','joint'):
            case='original' if mode=='off' else 'geometry'
            for j,target in enumerate(targets):
                old=ctx.cache[int(target['image_id'])]['final'][case]
                if any(not torch.equal(out[k][j].cpu(),old[k]) for k in ('pred_logits','pred_boxes')):
                    raise RuntimeError('Reference endpoints differ from 24965')
    if (not torch.equal(features['off'],features['coordinate'])
            or not torch.equal(features['joint'],features['attention'])
            or torch.equal(features['off'],features['joint'])):
        raise RuntimeError('Failed to isolate first-layer input')


@torch.no_grad()
def run(args):
    dist_utils.setup_distributed(seed=0)
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    cfg,model,meta=build_model(args)
    model.to(device).eval()
    criterion=cfg.criterion.to(device).eval()
    payload=torch.load(GEOM/'geometry_step_200.pth',map_location='cpu',weights_only=False)
    cache=torch.load(CACHE,map_location='cpu',weights_only=False)
    if (dist_utils.get_world_size()!=8 or meta['epoch']!=85 or criterion.weight_dict.get('loss_ddf',0.)
            or payload['initialization']['expected_metrics']!=meta['expected_metrics']
            or cache['initialization']['expected_metrics']!=meta['expected_metrics'] or payload['step']!=200):
        raise RuntimeError('Expected 24963 head and 24965 reference endpoints')
    head=CoarseBoundaryGeometryHead()
    head.load_state_dict(payload['head'],strict=True)
    head.to(device).eval().requires_grad_(False)
    val=dist_utils.warp_loader(cfg.val_dataloader,shuffle=False)
    out=args.output
    if dist_utils.is_main_process():
        out.mkdir(exist_ok=False)
        write_json(out/'settings.json',dict(meta,head=str(GEOM/'geometry_step_200.pth'),
                    cache=str(CACHE),updates=0,arms=MODES))
    results,records={},{}
    with Paths(model,head,cache['images']) as ctx:
        frozen=snapshot_frozen_state(model)
        check_batch(ctx,model,val,device)
        for mode in MODES:
            ctx.begin(mode)
            case=evaluate_model(cfg,model,criterion,RecordingLoader(val,ctx),device,85)
            shards=[None]*8 if dist_utils.is_main_process() else None
            torch.distributed.gather_object(ctx.records,object_gather_list=shards,dst=0)
            if dist_utils.is_main_process():
                rows=[pair for s in shards for pair in s.items()]
                records[mode]=dict(rows)
                if len(rows)!=548 or records[mode].keys()!=cache['images'].keys():
                    raise RuntimeError('Expected 548 unique predictions per mode')
                results[mode]=dict(metrics12=case['metrics12'],images=case['unique_evaluated_images'],
                    delta_points=[100*(x-y) for x,y in zip(case['metrics12'],meta['expected_metrics'])])
        check_frozen_state(model,frozen)
    torch.distributed.barrier()
    if dist_utils.is_main_process():
        torch.save(records,out/'records.pt')
        stats=matched_rows(cache['images'],records)
        joint=json.loads((GEOM/'comparison_step_200.json').read_text())['geometry_on']['metrics12']
        results['joint_cached']=dict(metrics12=joint,delta_points=[100*(x-y) for x,y in zip(joint,meta['expected_metrics'])])
        write_json(out/'report.json',dict(cases=results,small=stats,frozen_state_exact=True,
            first_batch_endpoints_exact=True,first_layer_isolated=True,original_and_shifted_boxes_exact=True))
    dist_utils.cleanup()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','reference','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
