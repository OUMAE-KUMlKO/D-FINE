"""Use the fixed 25052 rule across two other EMA states without refitting."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_c_level_competition import (
    Competition,
    RecordingLoader,
    dist_utils,
    build_model,
    evaluate_model,
    write_json,
    snapshot_frozen_state,
    check_frozen_state,
)


def endpoint(args, num, device, readout):
    prior = json.loads((args.prior / f'epoch_{num}.json').read_text())
    args.checkpoint = args.checkpoint.with_name(f'epoch_{num:03d}.pth')
    cfg, model, meta = build_model(args)
    model.to(device).eval()
    frozen = snapshot_frozen_state(model)
    criterion = cfg.criterion.to(device).eval()
    ref = meta['expected_metrics']
    if (
        meta['completed_epochs'] != num
        or prior['cases']['original']['metrics12'] != ref
        or prior['meta']['checkpoint'] != meta['checkpoint']
        or criterion.weight_dict.get('loss_ddf', 0.0)
    ):
        raise ValueError('EMA or DDF mismatch')
    val = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    cases = {k + '_cached': prior['cases'][k] for k in ('original', 'static')}
    with Competition(model, 'level', readout) as ctx:
        result = evaluate_model(cfg, model, criterion, RecordingLoader(val, ctx), device, num - 1)
        counts = torch.tensor(
            [len(ctx.records), sum(len(x['incoming']) for x in ctx.records.values())], device=device
        )
        torch.distributed.all_reduce(counts)
        if counts.tolist() != [548, prior['cases']['static']['replacements']]:
            raise RuntimeError('Count mismatch')
        result.update(
            replacements=int(counts[1]),
            delta_points=[100 * (x - y) for x, y in zip(result['metrics12'], ref)],
        )
        cases['level'] = result
    check_frozen_state(model, frozen)
    if dist_utils.is_main_process():
        write_json(args.output / f'epoch_{num}.json', dict(cases=cases, meta=meta, frozen_state_exact=True))
    torch.distributed.barrier()


@torch.no_grad()
def run(args):
    dist_utils.setup_distributed(seed=0)
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    readout = torch.load(args.readout, map_location=device, weights_only=True)
    if dist_utils.get_world_size() != 8 or readout['modes'][0] != 'static':
        raise RuntimeError('Unexpected resources or risk readout')
    if dist_utils.is_main_process():
        args.output.mkdir(exist_ok=False)
        write_json(
            args.output / 'settings.json',
            dict(
                prior=str(args.prior),
                readout=str(args.readout),
                config=str(args.config),
                completed_epochs=[80, 90],
                updates=0,
            ),
        )
    for num in (80, 90):
        endpoint(args, num, device, readout)
    dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'prior', 'readout', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
