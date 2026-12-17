"""Verify batched level competition and isolate learned budget vs ordering."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.c_level_selection import level_c_selection
from tools.evaluate_c_static_selection import (
    Identities,
    RecordingLoader,
    model_forward,
    dist_utils,
    build_model,
    evaluate_model,
    write_json,
    snapshot_frozen_state,
    check_frozen_state,
)


@torch.no_grad()
def run(args):
    dist_utils.setup_distributed(seed=0)
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg, model, meta = build_model(args)
    model.to(device).eval()
    frozen = snapshot_frozen_state(model)
    criterion = cfg.criterion.to(device).eval()
    prior = json.loads(args.reference_report.read_text())['cases']
    if (
        meta['epoch'] != 85
        or dist_utils.get_world_size() != 8
        or criterion.weight_dict.get('loss_ddf', 0.0)
        or prior['level']['unique_evaluated_images'] != 548
    ):
        raise RuntimeError('Expected the 25052 source detector')
    modes = ('level', 'hybrid', 'discount')
    if dist_utils.is_main_process():
        args.output.mkdir(exist_ok=False)
        write_json(
            args.output / 'settings.json',
            dict(
                meta,
                reference_report=str(args.reference_report),
                readout=str(args.readout),
                modes=modes,
                updates=0,
            ),
        )
        target = torch.load(
            args.reference_report.with_name('records.pt'), map_location='cpu', weights_only=False
        )['level']
    val = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    images = next(iter(val))[0].to(device)
    orig, _ = model_forward(model, images, True)
    cases = {}
    for mode in modes:
        capture = Identities()
        with level_c_selection(model, args.readout, mode):
            handle = model.frontend.register_forward_hook(capture.record)
            try:
                r = evaluate_model(cfg, model, criterion, RecordingLoader(val, capture), device, 85)
            finally:
                handle.remove()
        ids = [pair for shard in dist_utils.all_gather(capture.ids) for pair in shard.items()]
        if mode == 'level' and r['metrics12'] != prior['level']['metrics12']:
            raise RuntimeError('25052 metrics not reproduced')
        if dist_utils.is_main_process():
            if len(ids) != 548 or dict(ids).keys() != target.keys():
                raise RuntimeError('Missing images')
            diff = changed = 0
            for i, selected in ids:
                sel = torch.tensor(selected)
                old = target[i]['original']
                if sel[sel != old].tolist() != target[i]['incoming'] or len(sel.unique()) != len(sel):
                    raise RuntimeError('Changed additions or repeated identity')
                diff += int((sel != target[i]['selected']).sum())
                changed += len(set(selected) - set(target[i]['selected'].tolist()))
            if mode == 'level' and diff:
                raise RuntimeError('Batch selector changed original order')
            r.update(
                changed_slots=diff,
                changed_members=changed,
                delta_points=[100 * (x - y) for x, y in zip(r['metrics12'], meta['expected_metrics'])],
            )
            cases[mode] = r
    after, _ = model_forward(model, images, True)
    if any(not torch.equal(orig[k], after[k]) for k in ('pred_boxes', 'pred_logits')):
        raise RuntimeError('Original pass not restored')
    check_frozen_state(model, frozen)
    if dist_utils.is_main_process():
        write_json(
            args.output / 'report.json',
            dict(
                cases=cases,
                original_restored=True,
                frozen_state_exact=True,
                incoming_equal=True,
                level_metrics_exact=True,
            ),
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
