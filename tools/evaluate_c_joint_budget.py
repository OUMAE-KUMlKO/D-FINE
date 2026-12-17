"""C entry/exit budget without refitting, plus transfer around the source EMA."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.evaluate_c_coverage_risk import (
    QualifiedSwapContext, RecordingLoader, KEYS, role_features, select_risk, dist_utils,
    build_model, evaluate_model, write_json, snapshot_frozen_state, check_frozen_state,
)
from tools.evaluate_c_entrant_value import entrant_features
from tools.diagnose_c_coarse_geometry_transfer import distributed_padding_mask


def joint(old,slots,risk,options,value):
    n=min(len(risk),len(value))
    v,order=value.sort(descending=True,stable=True)
    safe=risk.sort(stable=True).values
    count=int((v[:n]>safe[:n]).sum())
    return dict(joint=select_risk(old,slots,options[order[:count]],risk),
                order=select_risk(old,slots,options[:count],risk))


class JointBudget(QualifiedSwapContext):
    def __init__(self,model,active,entry):
        super().__init__(model)
        self.active,self.entry=active,entry
        self.targets=None

    def begin(self,mode):
        self.mode,self.batch,self.records=mode,-1,{}

    def _regather(self,module,args,output):
        self.batch+=1
        p=output['pool']
        ev=self.raw_evidence.reshape(*p['boxes'].shape[:2],4,3,32)
        choices=[]
        pad=distributed_padding_mask(dist_utils.get_rank(),self.batch,4,8,548,len(self.targets))
        for j,old in enumerate(p['selected_local']):
            local={k:p[k][j] for k in KEYS}
            slots,x,add=role_features(local)
            cost=(x@self.active['w']+self.active['b'])[:,0]
            if self.mode=='static':
                chosen=select_risk(old,slots,add,cost)
            else:
                _,options,features=entrant_features(local,ev[j],self.active['w'],self.active['b'])
                benefit=(features@self.entry['w']+self.entry['b'])[:,1]
                chosen=joint(old,slots,cost.sigmoid(),options,benefit.sigmoid())[self.mode]
            choices.append(chosen)
            if not pad[j]:
                self.records[int(self.targets[j]['image_id'])]=(
                    len(add),torch.where(old!=chosen)[0].cpu().tolist(),chosen[old!=chosen].cpu().tolist())
        self.selected_override=torch.stack(choices)
        return super()._regather(module,args,output)


def endpoint(args,device,active,entry,num):
    if num!=86:
        args.checkpoint=args.checkpoint.with_name(f'epoch_{num:03d}.pth')
    cfg,model,meta=build_model(args)
    if meta['completed_epochs']!=num or model.frontend.query_gate is not None:
        raise RuntimeError('Unexpected EMA')
    model.to(device).eval()
    frozen=snapshot_frozen_state(model)
    criterion=cfg.criterion.to(device).eval()
    if criterion.weight_dict.get('loss_ddf',0.):
        raise RuntimeError('Expected DDF off')
    epoch=num-1
    val=dist_utils.warp_loader(cfg.val_dataloader,shuffle=False)
    if num==86:
        base=json.loads(args.entry_report.read_text())['cases']
        cases={'original_cached':base['original_cached'],'static_cached':base['static'],'unique_cached':base['unique']}
        modes=('joint','order')
        ref=cases['original_cached']['metrics12']
    else:
        original=evaluate_model(cfg,model,criterion,val,device,epoch)
        cases={'original':original}
        ref=original['metrics12']
        modes=('static','joint')
    if ref!=meta['expected_metrics']:
        raise RuntimeError(f'Original EMA metrics mismatch: {num}')
    with JointBudget(model,active,entry) as ctx:
        for mode in modes:
            ctx.begin(mode)
            case=evaluate_model(cfg,model,criterion,RecordingLoader(val,ctx),device,epoch)
            rows=[v for part in dist_utils.all_gather(ctx.records) for v in part.items()]
            if len(rows)!=548 or len(dict(rows))!=548:
                raise RuntimeError('Missing images')
            if mode=='joint':
                outgoing={i:v[1] for i,v in rows}
            if mode=='order' and outgoing!={i:v[1] for i,v in rows}:
                raise RuntimeError('Different removals for equal-count control')
            lengths=[(k,len(ids)) for _,(k,ids,_) in rows]
            case.update(replacements=sum(n for k,n in lengths),
                        more=sum(n>k for k,n in lengths),fewer=sum(n<k for k,n in lengths),
                        default_count=sum(k for k,n in lengths),
                        delta_points=[100*(x-y) for x,y in zip(case['metrics12'],ref)])
            cases[mode]=case
    check_frozen_state(model,frozen)
    if dist_utils.is_main_process():
        write_json(args.output/f'epoch_{num}.json',dict(cases=cases,meta=meta,
                   frozen_state_exact=True,original_cached=num==86))
    torch.distributed.barrier()


@torch.no_grad()
def run(args):
    dist_utils.setup_distributed(seed=0)
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    active,entry=[torch.load(p.with_name('readout.pt'),map_location=device,weights_only=False)
                  for p in (args.reference_report,args.entry_report)]
    if active['modes'][0]!='static' or entry['modes'][1]!='unique' or dist_utils.get_world_size()!=8:
        raise RuntimeError('Unexpected readout or world size')
    if dist_utils.is_main_process():
        args.output.mkdir(exist_ok=False)
        write_json(args.output/'settings.json',dict(risk=str(args.reference_report),entry=str(args.entry_report),
                   config=str(args.config),completed_epochs=[86,80,90],updates=0))
    for num in (86,80,90):
        endpoint(args,device,active,entry,num)
    dist_utils.cleanup()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','reference','reference-report','entry-report','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
