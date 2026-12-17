"""Compare cross-level competition scopes with the same entrants as static."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_c_coverage_risk import (
    Backup,
    QualifiedSwapContext,
    RecordingLoader,
    KEYS,
    role_features,
    dist_utils,
    build_model,
    evaluate_model,
    write_json,
    snapshot_frozen_state,
    check_frozen_state,
    _iou,
)


def feature_level(idx):
    return (idx >= 6400).long() + (idx >= 8000).long()


def decide(risk, boss, levels, boss_levels, k, mode):
    order = risk.argsort(stable=True)
    if not k or mode == 'static':
        return order[:k]
    group = dict(group=boss, level=boss_levels, image=boss * 0)[mode]
    quotas = F.one_hot(group[order[:k]], 300).sum(0)
    cross = levels != boss_levels
    ranked = order[cross[order].int().argsort(descending=True, stable=True)]
    keys = group[ranked]
    positions = F.one_hot(keys, 300).cumsum(0).gather(1, keys[:, None]).squeeze(1)
    return ranked[positions <= quotas[keys]]


def allocate(p, w, b, mode):
    old = p['selected_local']
    slots, x, add = role_features(p)
    score = (x @ w + b)[:, 0]
    boxes = p['boxes'][old]
    cls = p['logits'][old].argmax(1)
    native = p['base_logits'][old, cls]
    edges = (
        (_iou(boxes, boxes) >= 0.5) & (native[:, None] < native[None, :]) & (cls[:, None] == cls[None, :])
    ).tril(-1)
    boss = (edges & ~edges.any(1)[None, :])[slots].int().argmax(1)
    levels = feature_level(p['ids'][old])
    ix = decide(score, boss, levels[slots], levels[boss], len(add), mode)
    new = old.clone()
    new[slots[ix].sort().values] = add
    return new


class Competition(Backup):
    def __init__(self, model, mode, readout):
        super().__init__(model, mode)
        self.readout = readout

    def _regather(self, module, args, output):
        self.batch += 1
        p = output['pool']
        self.selected_override = torch.stack(
            [
                allocate(
                    {k: p[k][j] for k in (*KEYS, 'ids')}, self.readout['w'], self.readout['b'], self.mode
                )
                for j in range(len(p['boxes']))
            ]
        )
        return QualifiedSwapContext._regather(self, module, args, output)


@torch.no_grad()
def run(args):
    dist_utils.setup_distributed(seed=0)
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg, model, meta = build_model(args)
    model.to(device).eval()
    frozen = snapshot_frozen_state(model)
    criterion = cfg.criterion.to(device).eval()
    ref = meta['expected_metrics']
    prior = json.loads(args.reference_report.read_text())['cases']
    readout = torch.load(args.readout, map_location=device, weights_only=True)
    if (
        readout['modes'][0] != 'static'
        or meta['epoch'] != 85
        or prior['original']['metrics12'] != ref
        or dist_utils.get_world_size() != 8
        or criterion.weight_dict.get('loss_ddf', 0.0)
    ):
        raise RuntimeError('Expected the 25047 source')
    modes = ('static', 'group', 'level', 'image')
    if dist_utils.is_main_process():
        args.output.mkdir(exist_ok=False)
        write_json(
            args.output / 'settings.json', dict(meta, readout=str(args.readout), modes=modes, updates=0)
        )
    val = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    cases, records = {}, {}
    for mode in modes:
        with Competition(model, mode, readout) as ctx:
            result = evaluate_model(cfg, model, criterion, RecordingLoader(val, ctx), device, 85)
            shards = [None] * 8 if dist_utils.is_main_process() else None
            torch.distributed.gather_object(ctx.records, object_gather_list=shards, dst=0)
        if mode == 'static' and result['metrics12'] != prior['static']['metrics12']:
            raise RuntimeError('Changed baseline')
        if dist_utils.is_main_process():
            rows = [pair for shard in shards for pair in shard.items()]
            records[mode] = dict(rows)
            if len(rows) != 548 or len(records[mode]) != 548:
                raise RuntimeError('Invalid evaluation images')
            ref_rows = records['static']
            if any(v['incoming'] != ref_rows[i]['incoming'] for i, v in rows):
                raise RuntimeError('Expected the same entrants')
            changed = [
                len(set(v['selected'].tolist()) - set(ref_rows[i]['selected'].tolist())) for i, v in rows
            ]
            result.update(
                changed_members=sum(changed),
                affected_images=sum(bool(v) for v in changed),
                replacements=sum(len(r['incoming']) for _, r in rows),
                delta_points=[100 * (x - y) for x, y in zip(result['metrics12'], ref)],
            )
            cases[mode] = result
    check_frozen_state(model, frozen)
    if dist_utils.is_main_process():
        torch.save(records, args.output / 'records.pt')
        write_json(
            args.output / 'report.json',
            dict(cases=cases, static_exact=True, frozen_state_exact=True, incoming_equal=True),
        )
    dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'reference-report', 'readout', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
