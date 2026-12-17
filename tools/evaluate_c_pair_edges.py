"""Edge choice for known C competition pairs, with unchanged static membership."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.c_static_selection import StaticSelection, _take, _overlap
from tools.c_coarse_boundary_geometry import CoarseBoundaryGeometryHead
from tools.evaluate_c_coverage_risk import (
    QualifiedSwapContext, RecordingLoader, dist_utils, build_model, evaluate_model, write_json,
    snapshot_frozen_state, check_frozen_state,
)
from tools.diagnose_c_coarse_geometry_transfer import distributed_padding_mask


def pair_owner(boxes,logits,base,dropped):
    n=boxes.shape[1]
    cls=logits.argmax(2)
    native=base.gather(2,cls[...,None]).squeeze(2)
    edges=((cls[:,:,None]==cls[:,None,:])&(native[:,:,None]<native[:,None,:])
           &(_overlap(boxes,n)>=.5)).tril(-1)
    edges=edges&~edges.any(2)[:,None,:]
    boss=edges.int().argmax(2)
    index=torch.arange(n,device=boxes.device)[None,:].expand_as(boss)
    first=torch.full_like(boss,n).scatter_reduce_(1,boss,index.masked_fill(~dropped,n),reduce='amin')
    return first.clamp_max(n-1),first<n


def sides(boxes):
    half=boxes[...,2:]/2
    return torch.cat([boxes[...,:2]-half,boxes[...,:2]+half],-1)


def transfer(raw,old,corr,donor,keep,mode):
    a,ca=sides(old),sides(corr)
    b,cb=_take(a,donor),_take(ca,donor)
    gate=keep[...,None]&((ca-b).abs()<(ca-a).abs())&((cb-b).abs()<(cb-a).abs())
    move=torch.where(gate,(b if mode=='donor' else ca)-a,0.)
    delta=torch.cat([(move[...,:2]+move[...,2:])/2,move[...,2:]-move[...,:2]],-1)
    target=(old+delta).clamp(1e-6,1-1e-6)
    changed=raw+(target.logit()-old.clamp(1e-6,1-1e-6).logit())
    return torch.where(delta!=0,changed,raw),gate


class PairContext(QualifiedSwapContext):
    def __init__(self,model,policy,head):
        super().__init__(model)
        self.policy,self.head=policy,head
        self.targets=None

    def begin(self,mode):
        self.mode,self.records,self.batch=mode,{},-1

    def _regather(self,module,args,output):
        self.batch+=1
        p=output['pool']
        old=p['selected_local']
        self.selected_override=self.policy(p)
        result=super()._regather(module,args,output)
        boxes=_take(p['boxes'],old)
        dropped=old!=self.selected_override
        donor,keep=pair_owner(boxes,_take(p['logits'],old),_take(p['base_logits'],old),dropped)
        if (keep&dropped).any():
            raise RuntimeError('Removed leader')
        raw=_take(p['coarse_unact'],old)
        corr=self.head(_take(self.raw_evidence,old),raw,boxes.new_tensor([640,640]))['boxes']
        new,gate=transfer(raw,boxes,corr,donor,keep,self.mode)
        if self.mode!='static':
            result['boxes_unact']=torch.where(keep[...,None],new,result['boxes_unact'])
        pad=distributed_padding_mask(dist_utils.get_rank(),self.batch,4,8,548,len(self.targets))
        changed=(result['boxes_unact']!=_take(p['coarse_unact'],self.selected_override)).any(-1)
        if (changed&~gate.any(-1)).any() or not torch.isfinite(result['boxes_unact']).all():
            raise RuntimeError('Invalid intervention')
        for j,t in enumerate(self.targets):
            if not pad[j]:
                self.records[int(t['image_id'])]=(self.selected_override[j].cpu().tolist(),
                    torch.where(gate[j].flatten())[0].cpu().tolist(),int(keep[j].sum()),int(changed[j].sum()))
        return result


@torch.no_grad()
def run(args):
    dist_utils.setup_distributed(seed=0)
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    cfg,model,meta=build_model(args)
    model.to(device).eval()
    frozen=snapshot_frozen_state(model)
    criterion=cfg.criterion.to(device).eval()
    prior=json.loads(args.reference_report.read_text())['cases']
    trained=torch.load(args.geometry,map_location='cpu',weights_only=False)
    if (meta['epoch']!=85 or prior['original']['metrics12']!=meta['expected_metrics']
            or dist_utils.get_world_size()!=8 or criterion.weight_dict.get('loss_ddf',0.)
            or trained['step']!=200 or trained['initialization']['expected_metrics']!=meta['expected_metrics']):
        raise ValueError('Expected original static source and 24963 readout')
    head=CoarseBoundaryGeometryHead()
    head.load_state_dict(trained['head'],strict=True)
    head.to(device).eval()
    policy=StaticSelection.from_readout(args.readout).to(device)
    if dist_utils.is_main_process():
        args.output.mkdir(exist_ok=False)
        write_json(args.output/'settings.json',dict(meta,reference_report=str(args.reference_report),
                   readout=str(args.readout),geometry=str(args.geometry),updates=0))
    val=dist_utils.warp_loader(cfg.val_dataloader,shuffle=False)
    cases={}
    ref=meta['expected_metrics']
    with PairContext(model,policy,head) as ctx:
        for mode in ('static','self','donor'):
            ctx.begin(mode)
            result=evaluate_model(cfg,model,criterion,RecordingLoader(val,ctx),device,85)
            rows=[pair for part in dist_utils.all_gather(ctx.records) for pair in part.items()]
            if len(rows)!=548 or len(dict(rows))!=548:
                raise RuntimeError('Missing images')
            current={i:v[:3] for i,v in rows}
            if mode=='static':
                check=current
                if result['metrics12']!=prior['static']['metrics12']:
                    raise RuntimeError('25047 mismatch')
            elif current!=check:
                raise RuntimeError('Different selection or gate')
            result.update(pairs=sum(v[2] for _,v in rows),edges=sum(len(v[1]) for _,v in rows),
                changed=sum(v[3] for _,v in rows),
                delta_points=[100*(x-y) for x,y in zip(result['metrics12'],ref)])
            cases[mode]=result
    check_frozen_state(model,frozen)
    if dist_utils.is_main_process():
        write_json(args.output/'report.json',dict(cases=cases,static_exact=True,
            frozen_state_exact=True,same_members_and_edges=True))
    dist_utils.cleanup()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','reference','reference-report','readout','geometry','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
