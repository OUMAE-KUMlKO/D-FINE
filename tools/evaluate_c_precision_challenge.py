"""GT-assisted better-coarse-box challengers on already covered small targets."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from tools.c_precision_challenge import NATIVE, budget_matrix
from tools.diagnose_c_coarse_geometry_transfer import distributed_padding_mask
from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext
from tools.evaluate_c_native_anchor_pair import evaluate_model
from tools.evaluate_c_reranking_strength import RecordingLoader, build_model, write_json
from tools.train_g5_cache_adaptation_pair import snapshot_frozen_state, check_frozen_state

MODES = {'original': None, 'replace': 2, 'supplement': 3}


class ChallengeContext(QualifiedSwapContext):
    def __init__(self, model, mode, plans, baseline):
        super().__init__(model)
        self.model, self.mode, self.plans, self.baseline = model, mode, plans, baseline
        self.targets, self.batch, self.rows = None, -1, {}

    def _regather(self, module, args, output):
        self.batch += 1
        pool = output['pool']
        selected = pool['selected_local'].clone()
        self.padding = distributed_padding_mask(dist_utils.get_rank(),self.batch,4,8,548,len(self.targets))
        for i,target in enumerate(self.targets):
            if self.padding[i]:
                continue
            key = int(target['image_id'])
            ref = self.baseline[key]
            if (not torch.equal(selected[i].cpu(),ref['modes']['original']['selected_local'])
                    or not torch.equal(pool['ids'][i].cpu(),ref['pool']['ids'])
                    or not torch.equal(pool['boxes'][i].cpu(),ref['pool']['boxes'])):
                raise RuntimeError('Original candidate identities/boxes changed')
            if self.mode == 'original' or key not in self.plans:
                continue
            plan = self.plans[key].to(selected.device)
            selected[i,plan[:,MODES[self.mode]]] = plan[:,1]
            if (selected[i]!=pool['selected_local'][i]).sum() != len(plan):
                raise RuntimeError('Unexpected number of changed slots')
        self.selected_override = None if self.mode == 'original' else selected
        return super()._regather(module,args,output)

    def observe(self, module, args, output):
        for i,target in enumerate(self.targets):
            if self.padding[i]:
                continue
            key = int(target['image_id'])
            ref = self.baseline[key]
            if self.mode == 'original' or key not in self.plans:
                for field in ('pred_logits','pred_boxes'):
                    if not torch.equal(output[field][i].cpu(),ref['modes']['original'][field]):
                        raise RuntimeError('Unchanged original predictions differ')
            if key not in self.plans:
                continue
            gt, incoming, owner, spare = self.plans[key].unbind(1)
            logits = output['pred_logits'][i]
            top = logits.sigmoid().flatten().topk(300).indices.cpu()
            boxes = output['pred_boxes'][i].cpu()
            matrix = budget_matrix(boxes,top,10,ref['gt_boxes'],ref['gt_labels'])[:,gt]
            best = matrix.amax(0)
            if self.mode == 'original' and not ((best >= .5) & (best < .75)).all():
                raise RuntimeError('Original precision targets are outside the planned interval')
            slot = spare if self.mode=='supplement' else owner
            own = (matrix * ((top//10)[:,None]==slot)).amax(0)
            self.rows[key] = dict(targets=len(gt), retained50=int((best>=.5).sum()),
                reached75=int((best>=.75).sum()), slot50=int((own>=.5).sum()),
                slot75=int((own>=.75).sum()), best_iou_sum=float(best.double().sum()))

    def __enter__(self):
        super().__enter__()
        self._handles.append(self.model.register_forward_hook(self.observe))
        return self


def run(args):
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size()!=8:
        raise ValueError('Expected one eight-GPU node')
    device = torch.device('cuda',int(os.environ['LOCAL_RANK']))
    cfg,model,meta = build_model(args)
    plan = json.loads(args.plan.read_text())
    plans = {int(k):torch.tensor(v) for k,v in plan['actions'].items()}
    source = torch.load(NATIVE,map_location='cpu',weights_only=False)
    if (meta['epoch']!=85 or meta['expected_metrics']!=source['initialization']['expected_metrics']
            or meta['checkpoint']!=source['initialization']['checkpoint'] or len(source['images'])!=548):
        raise RuntimeError('Expected original epoch86 source')
    model.to(device).eval()
    frozen = snapshot_frozen_state(model)
    criterion = cfg.criterion.to(device).eval()
    if criterion.weight_dict.get('loss_ddf',0.) or model.frontend.query_gate is not None:
        raise RuntimeError('Expected DDF off and unchanged C')
    if dist_utils.is_main_process():
        args.output.mkdir(exist_ok=False)
        write_json(args.output/'settings.json',dict(meta,counts=plan['counts'],plan=str(args.plan),
                    gt_assisted=True,updates=0,modes=list(MODES)))
    val=dist_utils.warp_loader(cfg.val_dataloader,shuffle=False)
    cases={}
    for mode in MODES:
        with ChallengeContext(model,mode,plans,source['images']) as context:
            result=evaluate_model(cfg,model,criterion,RecordingLoader(val,context),device,85)
            rows=[x for part in dist_utils.all_gather(context.rows) for x in part.items()]
        if len(rows)!=len(plans) or dict(rows).keys()!=plans.keys():
            raise RuntimeError('Missing or duplicate intervention images')
        totals=Counter()
        for _,row in rows:
            totals.update(row)
        if totals['targets'] != plan['counts']['paired']:
            raise RuntimeError('Unexpected target count')
        if mode=='original' and result['metrics12']!=meta['expected_metrics']:
            raise RuntimeError('Source 12 metrics mismatch')
        result.update(gt_assisted_selection=mode!='original', target_stats=dict(totals),
                      delta_points=[100*(x-y) for x,y in zip(result['metrics12'],meta['expected_metrics'])])
        cases[mode]=result
        if dist_utils.is_main_process():
            write_json(args.output/f'{mode}.json', dict(result,by_image=dict(rows)))
    check_frozen_state(model,frozen)
    torch.distributed.barrier()
    if dist_utils.is_main_process():
        write_json(args.output/'report.json',dict(cases=cases,original_metrics_exact=True,
            frozen_state_exact=True,updates=0,gt_assisted=True))
    dist_utils.cleanup()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','reference','plan','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
