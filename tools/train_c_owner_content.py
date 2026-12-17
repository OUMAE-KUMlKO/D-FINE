"""Compare donor and self information for a C leader after a level-aware exchange."""

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
import traceback

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_c_level_competition import (
    allocate,
    QualifiedSwapContext,
    KEYS,
    dist_utils,
    build_model,
    evaluate_model,
    write_json,
    snapshot_frozen_state,
    check_frozen_state,
)
from tools.c_static_selection import _take
from tools.evaluate_c_pair_edges import pair_owner
from tools.c_selection_gradient_probe import dynamic_final_loss
from tools.train_c_local_selection_gradient_pair import model_forward
from tools.train_g5_cache_adaptation_pair import capture_torch_rng, restore_torch_rng, same_torch_rng

ARMS = ('self', 'donor')
EPOCH, STEPS, LR = 85, 200, 1e-4


class ContentHead(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(640, 32), nn.SiLU(), nn.Linear(32, 256))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)

    def forward(self, features, mask):
        mem, evidence = features.split((256, 384), -1)
        x = torch.cat([F.layer_norm(mem, (256,)), F.layer_norm(evidence, (384,))], -1)
        return super().forward(x) * mask[..., None]


def owner_inputs(p, evidence, new):
    old = p['selected_local']
    donor, mask = pair_owner(
        _take(p['boxes'], old), _take(p['logits'], old), _take(p['base_logits'], old), old != new
    )
    if (mask & (new != old)).any():
        raise RuntimeError('Displaced leader')
    own = torch.cat([_take(p['memory'], old), _take(evidence, old)], -1).detach()
    return own, _take(own, donor), mask


class OwnerContext(QualifiedSwapContext):
    def __init__(self, model, head, arm, readout):
        super().__init__(model)
        self.head, self.arm, self.readout = head, arm, readout

    def _regather(self, module, args, output):
        p = output['pool']
        self.selected_override = torch.stack(
            [
                allocate({k: p[k][j] for k in (*KEYS, 'ids')}, self.readout['w'], self.readout['b'], 'level')
                for j in range(len(p['boxes']))
            ]
        )
        res = super()._regather(module, args, output)
        if self.head is not None:
            a, b, self.mask = owner_inputs(p, self.raw_evidence, self.selected_override)
            self.features = a if self.arm == 'self' else b
            self.delta = self.head(self.features, self.mask)
            res['content'] = res['content'] + self.delta
        return res


def step_pair(model, heads, optimizers, images, targets, criterion, step, inspect, readout):
    count = images.new_tensor(sum(len(t['labels']) for t in targets))
    torch.distributed.all_reduce(count)
    normalizer = float((count / dist_utils.get_world_size()).clamp_min(1))
    rng = capture_torch_rng()
    rows = {}
    for arm in ARMS:
        restore_torch_rng(rng)
        optimizers[arm].zero_grad(set_to_none=True)
        with OwnerContext(model, heads[arm], arm, readout) as ctx:
            output, execution = model_forward(model, images, inspect)
            fixed = [
                ctx.selected_override,
                ctx.mask,
                ctx.pool['selected_boundary_evidence'],
                ctx.output['boxes_unact'],
            ]
            pred = [output[k].detach() for k in ('pred_logits', 'pred_boxes')]
            if arm == 'self':
                previous, features, initial, after = fixed, ctx.features, pred, capture_torch_rng()
            else:
                if any(not torch.equal(x, y) for x, y in zip(previous, fixed)) or not same_torch_rng(
                    after, capture_torch_rng()
                ):
                    raise RuntimeError('Paired detector inputs or RNG changed')
                if step == 0 and any(not torch.equal(x, y) for x, y in zip(initial, pred)):
                    raise RuntimeError('Zero heads differ')
                diff = (
                    float((features[ctx.mask] - ctx.features[ctx.mask]).abs().mean())
                    if ctx.mask.any()
                    else 0.0
                )
                if inspect and not diff > 0:
                    raise RuntimeError('No distinct active donor features')
            if (
                not ctx.delta.requires_grad
                or ctx.features.requires_grad
                or ctx.delta[~ctx.mask].count_nonzero()
            ):
                raise RuntimeError('Wrong training or masking path')
            rms = float(ctx.delta.detach().square().mean().sqrt())
            if (step == 0 and rms != 0.0) or (inspect and step == 1 and not rms > 0):
                raise RuntimeError('Wrong residual activation')
            losses, _ = dynamic_final_loss(output, targets, criterion, normalizer)
            loss = losses['total']
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite final detection loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(heads[arm].parameters(), 1.0, error_if_nonfinite=True)
            if inspect and not norm > 0:
                raise RuntimeError('No gradient through decoder')
            rows[arm] = dict(
                loss=float(loss.detach()),
                grad_norm=float(norm),
                rms=rms,
                leaders=int(ctx.mask.sum()),
                execution=execution,
            )
    for opt in optimizers.values():
        opt.step()
    return dict(arms=rows, feature_difference=diff, fixed_inputs_and_rng_exact=True)


def run(args):
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected one eight-GPU node')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    rank = dist_utils.get_rank()
    start = time.monotonic()
    out = args.output.resolve()
    preflight = args.phase == 'preflight'
    attempts = 2 if preflight else STEPS
    cfg, model, meta = build_model(args)
    model.to(device).eval()
    criterion = cfg.criterion.to(device).eval()
    nheads = model.decoder.decoder.layers[0].self_attn.num_heads
    if (
        nheads != 8
        or meta['epoch'] != EPOCH
        or round(meta['expected_metrics'][0] * 100, 6) != 30.354534
        or criterion.weight_dict.get('loss_ddf', 0.0)
        or criterion.boxes_weight_format is not None
        or criterion.alpha != 0.75
        or criterion.gamma != 2.0
        or any(p.requires_grad for p in model.parameters())
    ):
        raise ValueError('Expected frozen epoch86 EMA, native final VFL and DDF off')
    frozen = snapshot_frozen_state(model)
    readout = torch.load(args.readout, map_location=device, weights_only=True)
    prior = json.loads(args.reference_report.read_text())['cases']
    if not prior['level']['unique_evaluated_images'] == 548 or readout['modes'][0] != 'static':
        raise RuntimeError('Expected 25052 and 25047')
    level = prior['level']['metrics12']
    meta.update(
        arms=list(ARMS),
        head_parameters=28960,
        lr=LR,
        seed=0,
        readout=str(args.readout),
        data_epoch=EPOCH,
        preflight_steps=2,
        steps=STEPS,
        evaluation_steps=[100, 200],
        level=level,
        reference_report=str(args.reference_report),
        optimizer='AdamW wd0 clip1',
        final_loss='dynamic Hungarian VFL + 5 L1 + 2 GIoU',
        model_frozen=True,
        train_batch=16,
        val_batch=32,
        dtype='float32',
        method='level leader content residual',
        num_queries=300,
        g5_layers=6,
        ddf_weight=0.0,
        full_q=True,
    )
    if preflight:
        if rank == 0:
            out.mkdir(exist_ok=False)
            write_json(out / 'settings.json', meta)
    else:
        prev = json.loads((out / 'preflight.json').read_text())
        if (
            not prev['passed']
            or prev['successful_updates'] != 2
            or len(prev['ranks']) != 8
            or json.loads((out / 'settings.json').read_text()) != meta
        ):
            raise RuntimeError('Missing matching preflight')
        if rank == 0:
            with (out / 'training_started.json').open('x') as stream:
                json.dump(meta, stream)
    torch.distributed.barrier()
    shared = ContentHead()
    heads = {arm: copy.deepcopy(shared).to(device) for arm in ARMS}
    val = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    val.generator = torch.Generator().manual_seed(100000 + rank)

    def evaluate(arm, enabled=True):
        with OwnerContext(model, heads[arm] if enabled else None, arm, readout):
            result = evaluate_model(cfg, model, criterion, val, device, EPOCH)
        if (preflight or not enabled) and result['metrics12'] != level:
            raise RuntimeError('Zero or OFF does not reproduce level')
        return result

    if preflight:
        initial = {arm: evaluate(arm) for arm in ARMS}
        if rank == 0:
            write_json(out / 'initial_evaluation.json', dict(cases=initial, level_exact=True))
    parallel = {
        arm: torch.nn.parallel.DistributedDataParallel(
            heads[arm], device_ids=[device.index], broadcast_buffers=False
        )
        for arm in ARMS
    }
    opts = {arm: torch.optim.AdamW(heads[arm].parameters(), lr=LR, weight_decay=0.0) for arm in ARMS}
    loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
    loader.generator = torch.Generator().manual_seed(rank)
    loader.sampler.seed = 0
    loader.set_epoch(EPOCH)
    loader.sampler.set_epoch(EPOCH)
    if loader.batch_size != 2 or len(loader) != 404:
        raise ValueError('Expected 404 batches of 16')
    dist_utils.setup_seed(rank)
    iterator = iter(loader)
    evaluations, checks = {}, []
    for step in range(attempts):
        images, targets = next(iterator)
        images = images.to(device)
        targets = [
            {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets
        ]
        row = step_pair(model, parallel, opts, images, targets, criterion, step, preflight, readout)
        row.update(step=step + 1, image_ids=[int(t['image_id']) for t in targets])
        if preflight:
            checks.append(row)
        if rank == 0:
            with (out / f'{args.phase}_metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            if step == 0 or (step + 1) % 20 == 0:
                print('step', step + 1, row['arms'], flush=True)
        if not preflight and step + 1 in meta['evaluation_steps']:
            cases = {arm: evaluate(arm) for arm in ARMS}
            if rank == 0:

                def delta(arm, ref):
                    return [100 * (a - b) for a, b in zip(cases[arm]['metrics12'], ref)]

                comparison = dict(
                    step=step + 1,
                    cases=cases,
                    donor_minus_self_points=delta('donor', cases['self']['metrics12']),
                    delta_level_points={a: delta(a, level) for a in ARMS},
                    delta_initial_points={a: delta(a, meta['expected_metrics']) for a in ARMS},
                )
                evaluations[str(step + 1)] = comparison
                write_json(out / f'comparison_step_{step+1}.json', comparison)
                for arm in ARMS:
                    torch.save(
                        dict(
                            arm=arm,
                            step=step + 1,
                            head=heads[arm].state_dict(),
                            optimizer=opts[arm].state_dict(),
                            initialization=meta,
                        ),
                        out / f'{arm}_step_{step+1}.pth',
                    )
    # OFF retains the 25052 level selection.
    off = None if preflight else evaluate('donor', enabled=False)
    check_frozen_state(model, frozen)
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError('Frozen detector received gradients')
    ranks = dist_utils.all_gather(
        dict(
            rank=rank, successful_updates=attempts, skipped_updates=0, frozen_state_exact=True, checks=checks
        )
    )
    if rank == 0:
        summary = dict(
            passed=True,
            phase=args.phase,
            successful_updates=attempts,
            skipped_updates=0,
            ranks=ranks,
            elapsed_seconds=time.monotonic() - start,
            preflight_updates_discarded=True,
        )
        if not preflight:
            summary.update(evaluations=evaluations, off=off, off_metrics_exact=True)
        write_json(out / ('preflight.json' if preflight else 'final_comparison.json'), summary)
    dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'readout', 'reference-report', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--phase', choices=('preflight', 'train'), required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
