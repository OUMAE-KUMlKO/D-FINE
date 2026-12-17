"""GT diagnostic. Separate the content and spatial inputs of the same 25005 challengers."""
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
from tools.evaluate_c_precision_challenge import (
    NATIVE, ChallengeContext, RecordingLoader, build_model, check_frozen_state,
    evaluate_model, snapshot_frozen_state, write_json,
)

PRIOR = Path('/cluster/home/zzy/D-FINE/output/c_precision_challenge_20261217')
PARTS = ('reference','spatial','memory')


def combine(original, challenger, part):
    if part not in PARTS:
        raise ValueError(part)
    pool = original['pool']
    if part == 'spatial':
        pool = dict(pool, selected_boundary_evidence=challenger['pool']['selected_boundary_evidence'])
    return dict(original, pool=pool,
                content=(challenger if part == 'memory' else original)['content'],
                boxes_unact=(original if part == 'memory' else challenger)['boxes_unact'])


class PartContext(ChallengeContext):
    def __init__(self, model, part, plans, baseline):
        super().__init__(model, 'replace', plans, baseline)
        self.part = part
        self.changed = 0

    def _regather(self, module, args, output):
        challenger = super()._regather(module, args, output)
        result = combine(output, challenger, self.part)
        active = output['pool']['selected_local'] != self.selected_override
        pairs = [('content', self.part == 'memory'), ('boxes_unact', self.part != 'memory')]
        for key, expected in pairs:
            changed = (result[key] != output[key]).any(-1)
            if not torch.equal(changed, active if expected else torch.zeros_like(active)):
                raise RuntimeError(f'Unexpected {key} intervention')
        old = output['pool']['selected_boundary_evidence']
        new = result['pool']['selected_boundary_evidence']
        if not torch.equal(new[~active],old[~active]) or (self.part!='spatial' and new is not old):
            raise RuntimeError('Unexpected Q input change')
        self.changed += int(active.sum())
        self.pool, self.output = result['pool'], result
        return result


def run(args):
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size()!=8:
        raise ValueError('Expected eight GPUs')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg, model, meta = build_model(args)
    plan = json.loads(args.plan.read_text())
    prior = json.loads((PRIOR/'results/report.json').read_text())
    if (meta['epoch']!=85 or prior['cases']['original']['metrics12']!=meta['expected_metrics']
            or not prior['frozen_state_exact'] or plan['counts']['paired']!=365
            or plan != json.loads((PRIOR/'source/docs/query_improve_research'/args.plan.name).read_text())):
        raise RuntimeError('Require unchanged 25005 plan and source')
    plans = {int(k):torch.tensor(v) for k,v in plan['actions'].items()}
    baseline = torch.load(NATIVE,map_location='cpu',weights_only=False)['images']
    model.to(device).eval()
    criterion = cfg.criterion.to(device).eval()
    if criterion.weight_dict.get('loss_ddf',0.):
        raise RuntimeError('DDF must stay off')
    frozen = snapshot_frozen_state(model)
    if dist_utils.is_main_process():
        args.output.mkdir(exist_ok=False)
        write_json(args.output/'settings.json',dict(meta,plan=str(args.plan),prior=str(PRIOR),parts=list(PARTS),
                    counts=plan['counts'],gt_assisted=True,updates=0))
    val = dist_utils.warp_loader(cfg.val_dataloader,shuffle=False)
    cases = {}
    for part in PARTS:
        with PartContext(model,part,plans,baseline) as context:
            result = evaluate_model(cfg,model,criterion,RecordingLoader(val,context),device,85)
            shards = dist_utils.all_gather((context.changed,context.rows))
        rows = [x for _,block in shards for x in block.items()]
        if (sum(n for n,_ in shards)!=365 or len(rows)!=len(plans)
                or dict(rows).keys()!=plans.keys()):
            raise RuntimeError('Expected identical actions')
        totals = Counter()
        for _,row in rows:
            totals.update(row)
        if totals['targets']!=365:
            raise RuntimeError('Unexpected target count')
        result.update(gt_assisted=True,part=part,target_stats=dict(totals),
            delta_points=[100*(x-y) for x,y in zip(result['metrics12'],meta['expected_metrics'])])
        cases[part]=result
        if dist_utils.is_main_process():
            write_json(args.output/f'{part}.json',dict(result,by_image=dict(rows)))
    check_frozen_state(model,frozen)
    torch.distributed.barrier()
    if dist_utils.is_main_process():
        write_json(args.output/'report.json',dict(cases=cases,reference_job=25005,
            untouched_images_exact=True,original_selection_preserved=True,
            frozen_state_exact=True,updates=0,gt_assisted=True))
    dist_utils.cleanup()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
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
