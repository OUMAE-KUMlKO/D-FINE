"""Paired native/C evidence at the first self-attention, with a single frozen detector."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from tools.c_peer_prior import PeerContext, PeerPrior
from tools.c_selection_gradient_probe import dynamic_final_loss
from tools.train_c_local_selection_gradient_pair import model_forward
from tools.train_c_quality_rank_head import (
    build_model, evaluate_model, snapshot_frozen_state, check_frozen_state, write_json,
)
from tools.train_g5_cache_adaptation_pair import capture_torch_rng, restore_torch_rng, same_torch_rng

ARMS = ('native', 'boundary')
METHOD = 'selected_peer_bias_before_first_cross_attention'
EPOCH, STEPS, LR = 85, 200, 1e-3


def step_pair(model, heads, optimizers, images, targets, criterion, step, inspect):
    count = images.new_tensor(sum(len(t['labels']) for t in targets))
    torch.distributed.all_reduce(count)
    normalizer = float((count / dist_utils.get_world_size()).clamp_min(1))
    rng = capture_torch_rng()
    rows = {}
    for arm in ARMS:
        restore_torch_rng(rng)
        optimizers[arm].zero_grad(set_to_none=True)
        with PeerContext(model, heads[arm], arm) as ctx:
            output, execution = model_forward(model, images, inspect)
            if ctx.used != 1 or not ctx.bias.requires_grad or ctx.features.requires_grad:
                raise RuntimeError('Invalid first-layer priority path')
            fixed = [ctx.pool[k] for k in ('ids', 'selected_local', 'logits', 'boxes',
                                           'selected_boundary_evidence')]
            predictions = [output[k].detach() for k in ('pred_logits', 'pred_boxes')]
            if arm == 'native':
                inputs, native_features, first = fixed, ctx.features, predictions
                after_rng = capture_torch_rng()
            else:
                if not same_torch_rng(after_rng, capture_torch_rng()) or any(
                        not torch.equal(a, b) for a, b in zip(inputs, fixed)):
                    raise RuntimeError('Paired inputs, selected queries, Q evidence or RNG differ')
                if step == 0 and any(not torch.equal(a, b) for a, b in zip(first, predictions)):
                    raise RuntimeError('Zero-initialized paired predictions differ')
                feature_diff = float((native_features - ctx.features).abs().mean())
                if inspect and not feature_diff > 0:
                    raise RuntimeError('No distinct peer information')
            bias_rms = float(ctx.bias.detach().square().mean().sqrt())
            if (step == 0 and bias_rms != 0.) or (step == 1 and not bias_rms > 0):
                raise RuntimeError('Expected zero initial bias and a nonzero post-update bias')
            losses, _ = dynamic_final_loss(output, targets, criterion, normalizer)
            loss = losses['total']
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite final detection loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(heads[arm].parameters(), 1., error_if_nonfinite=True)
            if inspect and not norm > 0:
                raise RuntimeError('No gradient through real decoder')
            rows[arm] = dict(loss=float(loss.detach()), grad_norm=float(norm), bias_rms=bias_rms,
                             execution=execution, first_attention_calls=ctx.used)
    for opt in optimizers.values():
        opt.step()
    return dict(arms=rows, feature_mean_abs_difference=feature_diff, fixed_inputs_and_rng_exact=True)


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
    if (nheads != 8 or meta['epoch'] != EPOCH or round(meta['expected_metrics'][0]*100, 6) != 30.354534
            or criterion.weight_dict.get('loss_ddf', 0.) or criterion.boxes_weight_format is not None
            or criterion.alpha != .75 or criterion.gamma != 2. or any(p.requires_grad for p in model.parameters())):
        raise ValueError('Expected frozen epoch86 EMA, native final VFL and DDF off')
    frozen = snapshot_frozen_state(model)
    meta.update(method=METHOD, arms=list(ARMS), head_parameters=4*nheads, lr=LR, seed=0,
                data_epoch=EPOCH, preflight_steps=2, steps=STEPS, evaluation_steps=[100, 200],
                final_loss='dynamic Hungarian VFL + 5 L1 + 2 GIoU', optimizer='AdamW wd0 clip1',
                model_frozen=True, train_batch=16, val_batch=32, dtype='float32',
                features=['key max logit z-score', 'class cosine', 'z*IoU', 'cosine*IoU'],
                intervention='first decoder self-attention additive bias from fixed C-selected queries',
                num_queries=300, g5_layers=6, ddf_weight=0., full_q=True)
    if preflight:
        if rank == 0:
            out.mkdir(exist_ok=False)
            write_json(out/'settings.json', meta)
    else:
        prev = json.loads((out/'preflight.json').read_text())
        if (not prev['passed'] or prev['successful_updates'] != 2 or len(prev['ranks']) != 8
                or json.loads((out/'settings.json').read_text()) != meta):
            raise RuntimeError('Missing matching preflight')
        if rank == 0:
            with (out/'training_started.json').open('x') as stream:
                json.dump(meta, stream)
    torch.distributed.barrier()
    heads = {arm: PeerPrior(nheads).to(device) for arm in ARMS}
    val = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    val.generator = torch.Generator().manual_seed(100000 + rank)

    def evaluate(arm, enabled=True):
        with PeerContext(model, heads[arm], arm) as ctx:
            ctx.enabled = enabled
            result = evaluate_model(cfg, model, criterion, val, device, EPOCH)
            if ctx.used != int(enabled):
                raise RuntimeError('Unexpected peer intervention state')
            result.update(peer_bias_enabled=enabled, peer_inputs=arm, coefficients=heads[arm].weight.tolist())
            if (preflight or not enabled) and result['metrics12'] != meta['expected_metrics']:
                raise RuntimeError('Initial or disabled path does not restore source metrics')
            return result

    if preflight:
        initial = {arm: evaluate(arm) for arm in ARMS}
        if rank == 0:
            write_json(out/'initial_evaluation.json', dict(cases=initial, source_metrics_exact=True))
    parallel = {arm: torch.nn.parallel.DistributedDataParallel(heads[arm], device_ids=[device.index],
                broadcast_buffers=False) for arm in ARMS}
    opts = {arm: torch.optim.AdamW(heads[arm].parameters(), lr=LR, weight_decay=0.) for arm in ARMS}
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
        targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
        row = step_pair(model, parallel, opts, images, targets, criterion, step, preflight)
        row.update(step=step+1, image_ids=[int(t['image_id']) for t in targets])
        if preflight:
            checks.append(row)
        if rank == 0:
            with (out/f'{args.phase}_metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False)+'\n')
            if step == 0 or (step+1) % 20 == 0:
                print('step', step+1, row['arms'], flush=True)
        if not preflight and step+1 in meta['evaluation_steps']:
            cases = {arm: evaluate(arm) for arm in ARMS}
            if rank == 0:
                def delta(arm, ref):
                    return [100*(a-b) for a, b in zip(cases[arm]['metrics12'], ref)]
                comparison = dict(step=step+1, cases=cases,
                    boundary_minus_native_points=delta('boundary', cases['native']['metrics12']),
                    delta_initial_points={a: delta(a, meta['expected_metrics']) for a in ARMS})
                evaluations[str(step+1)] = comparison
                write_json(out/f'comparison_step_{step+1}.json', comparison)
                for arm in ARMS:
                    torch.save(dict(arm=arm, step=step+1, head=heads[arm].state_dict(),
                        optimizer=opts[arm].state_dict(), initialization=meta), out/f'{arm}_step_{step+1}.pth')
    # One shared frozen detector. OFF bypasses the entire peer feature and bias path.
    off = None if preflight else evaluate('boundary', enabled=False)
    check_frozen_state(model, frozen)
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError('Frozen detector received gradients')
    ranks = dist_utils.all_gather(dict(rank=rank, successful_updates=attempts, skipped_updates=0,
                                      frozen_state_exact=True, checks=checks))
    if rank == 0:
        summary = dict(passed=True, phase=args.phase, successful_updates=attempts, skipped_updates=0,
                       ranks=ranks, elapsed_seconds=time.monotonic()-start, preflight_updates_discarded=True)
        if not preflight:
            summary.update(evaluations=evaluations, off=off, off_metrics_exact=True)
        write_json(out/('preflight.json' if preflight else 'final_comparison.json'), summary)
    dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--phase', choices=('preflight', 'train'), required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
