"""Check the standalone batched selector on the original 548 images against 25047."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.c_static_selection import static_c_selection
from tools.evaluate_c_coverage_risk import (
    RecordingLoader, model_forward, dist_utils, build_model, evaluate_model, write_json,
    snapshot_frozen_state, check_frozen_state,
)
from tools.diagnose_c_coarse_geometry_transfer import distributed_padding_mask


class Identities:
    def __init__(self):
        self.batch=-1
        self.targets=None
        self.ids={}

    def record(self,module,args,output):
        self.batch+=1
        pad=distributed_padding_mask(dist_utils.get_rank(),self.batch,4,8,548,len(self.targets))
        selected=output['pool']['selected_local'].cpu()
        for j,t in enumerate(self.targets):
            if not pad[j]:
                self.ids[int(t['image_id'])]=selected[j].tolist()


@torch.no_grad()
def run(args):
    dist_utils.setup_distributed(seed=0)
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    cfg,model,meta=build_model(args)
    model.to(device).eval()
    frozen=snapshot_frozen_state(model)
    criterion=cfg.criterion.to(device).eval()
    prior=json.loads(args.reference_report.read_text())['cases']
    if (meta['epoch']!=85 or prior['original']['metrics12']!=meta['expected_metrics']
            or dist_utils.get_world_size()!=8 or criterion.weight_dict.get('loss_ddf',0.)):
        raise ValueError('Need the same frozen detector as 25047')
    if dist_utils.is_main_process():
        args.output.mkdir(exist_ok=False)
        write_json(args.output/'settings.json',dict(meta,reference_report=str(args.reference_report),
                   readout=str(args.readout),updates=0))
    val=dist_utils.warp_loader(cfg.val_dataloader,shuffle=False)
    samples=next(iter(val))[0].to(device)
    orig,_=model_forward(model,samples,True)
    capture=Identities()
    with static_c_selection(model,args.readout):
        handle=model.frontend.register_forward_hook(capture.record)
        try:
            result=evaluate_model(cfg,model,criterion,RecordingLoader(val,capture),device,85)
        finally:
            handle.remove()
    after,_=model_forward(model,samples,True)
    if any(not torch.equal(orig[k],after[k]) for k in ('pred_boxes','pred_logits')):
        raise RuntimeError('Removing selector changed original predictions')
    check_frozen_state(model,frozen)
    ids=[pair for shard in dist_utils.all_gather(capture.ids) for pair in shard.items()]
    if dist_utils.is_main_process():
        target=torch.load(args.reference_report.with_name('records.pt'),map_location='cpu',weights_only=False)['static']
        if len(ids)!=548 or dict(ids).keys()!=target.keys():
            raise RuntimeError('Expected one record per image')
        diff=sum(int((torch.tensor(s)!=target[i]['selected']).sum()) for i,s in ids)
        exact=result['metrics12']==prior['static']['metrics12']
        write_json(args.output/'report.json',dict(cases=dict(static=result),original_restored=True,
            frozen_state_exact=True,images=len(ids),changed_slots=diff,metrics_exact=exact))
        if diff or not exact:
            raise RuntimeError('Batched selection mismatch')
    torch.distributed.barrier()
    dist_utils.cleanup()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','reference','reference-report','readout','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
