#!/usr/bin/env python3
"""Evaluate and adapt a matched pair with only the first G5 head bypassed."""
import argparse
import gc
import gzip
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from tools.evaluate_boundary_first_sampling import DiagnosticLoader
from tools.evaluate_query_content_ablation import metric_vector
from tools.first_g5_replacement import (
    ARMS, PairCapture, build_model, configure_trainable, load_experiment_state, set_arm)
from tools.train_boundary_query import criterion_inputs, guard_raw_losses, require_finite, write_json
from tools.train_pre_reference_grad import HEAD_WEIGHT, reference_deviations, set_head_training_mode
from tools.train_sampling_g5_gate import (
    TrainableEMA, assert_frozen_unchanged, evaluate_model, snapshot_frozen)
from tools.train_tangent_sampling import step_optimizer


def difference(after, before):
    return [100 * (a-b) for a, b in zip(metric_vector(after), metric_vector(before))]


def paired_evaluation(args, device):
    cfg, model, provenance = build_model(args.config, args.checkpoint)
    model.float().to(device).eval().requires_grad_(False)
    criterion = cfg.criterion.to(device).eval()
    postprocessor = cfg.postprocessor.to(device)
    loader = DiagnosticLoader(dist_utils.warp_loader(cfg.val_dataloader, shuffle=False))
    capture = PairCapture(loader, criterion.matcher, initial=args.phase == 'initial')
    metrics = {}
    for arm in ARMS:
        if args.phase == 'final':
            checkpoint = torch.load(Path(args.output_dir)/arm/'epoch3.pth',
                                    map_location='cpu', weights_only=False)
            expected = load_experiment_state(model, checkpoint)
            if checkpoint['arm'] != arm or checkpoint['completed_epochs'] != 3:
                raise ValueError('Expected each arm at the fixed third-epoch raw endpoint')
            del checkpoint
        else:
            set_arm(model, arm)
            expected = provenance['expected_metrics'] if arm == 'control' else None
        capture.second = arm == 'replacement'
        with capture.attached(model):
            metrics[arm] = evaluate_model(model, criterion, postprocessor, loader,
                                         cfg.evaluator, device, 90)
        if expected is not None:
            reference_deviations(metrics[arm], expected)
    report, records = capture.result()
    report.update(checkpoint_load=provenance, phase=args.phase, metrics=metrics,
                  delta_pp=difference(metrics['replacement'], metrics['control']),
                  precision='FP32', total_batch_size=32)
    if dist_utils.is_main_process():
        root = Path(args.output_dir)
        write_json(root/f'{args.phase}_comparison.json', report)
        with gzip.open(root/f'{args.phase}_pairs.json.gz', 'wt') as handle:
            json.dump(records, handle, allow_nan=False)
        print(json.dumps(dict(phase=args.phase, metrics=metrics, delta_pp=report['delta_pp'])), flush=True)


def optimizer_for(selected):
    return torch.optim.AdamW(list(selected.values()), lr=1e-5,
                            weight_decay=1.25e-4, betas=(.9, .999))


def gradients(selected):
    groups = {'sampler': 0., 'first_decoder': 0.}
    for name, parameter in selected.items():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f'Missing/nonfinite trainable gradient: {name}')
        group = 'sampler' if name == HEAD_WEIGHT else 'first_decoder'
        groups[group] += float(parameter.grad.detach().float().square().sum())
    return {name: math.sqrt(value) for name, value in groups.items()}


def losses_for(model, criterion, samples, targets, step, epoch):
    with torch.cuda.amp.autocast():
        outputs = model(samples, targets=targets)
    with torch.cuda.amp.autocast(enabled=False):
        losses = criterion(criterion_inputs(outputs), targets, epoch=epoch,
                           step=step, global_step=(epoch-90)*404+step, epoch_step=404)
        require_finite(losses, 'criterion_losses')
        objective = sum(losses.values())
    return losses, objective


def to_device(samples, targets, device):
    return samples.to(device), [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                                for key, value in target.items()} for target in targets]


def preflight(model, criterion, loader, selected, source, frozen, device):
    """Two real DDP updates; restore every trained tensor and discard optimizer/scaler."""
    optimizer = optimizer_for(selected)
    scaler = torch.cuda.amp.GradScaler(init_scale=256., growth_interval=10000)
    set_head_training_mode(model)
    criterion.train()
    loader.set_epoch(90)
    loader.sampler.set_epoch(90)
    iterator, records = iter(loader), []
    for step in range(2):
        samples, targets = to_device(*next(iterator), device)
        optimizer.zero_grad(set_to_none=True)
        losses, objective = losses_for(model, criterion, samples, targets, step, 90)
        scaler.scale(objective).backward()
        scaler.unscale_(optimizer)
        norms = gradients(selected)
        if any(value <= 0 for value in norms.values()):
            raise RuntimeError('Expected nonzero gradients for sampler and first decoder')
        for name, parameter in dist_utils.de_parallel(model).named_parameters():
            if name not in selected and parameter.grad is not None:
                raise RuntimeError(f'Frozen tensor received gradient: {name}')
        norm = float(torch.nn.utils.clip_grad_norm_(list(selected.values()), .1))
        calls = []
        handle = optimizer.register_step_post_hook(lambda *unused: calls.append(True))
        try:
            scaler.step(optimizer)
            scaler.update()
        finally:
            handle.remove()
        if len(calls) != 1:
            raise RuntimeError('AMP skipped preflight update')
        records.append(dict(step=step+1, loss=float(objective.detach()), gradient_norm=norm,
                            group_gradient_norms=norms, updated=True))
        del losses, objective, samples, targets
    del iterator
    changes = {name: float((parameter.detach().cpu()-source[name]).abs().max())
               for name, parameter in selected.items()}
    if changes[HEAD_WEIGHT] <= 0 or not any(v > 0 for k, v in changes.items() if k != HEAD_WEIGHT):
        raise RuntimeError('Both sampler and first decoder must actually update')
    assert_frozen_unchanged(model, frozen, selected)
    with torch.no_grad():
        for name, parameter in selected.items():
            parameter.copy_(source[name].to(parameter))
    model.zero_grad(set_to_none=True)
    return dict(passed=True, steps=records, parameter_max_abs_changes=changes,
                transient_updates_discarded=True, frozen_unchanged=True)


def train_arm(args, device):
    rank = dist_utils.get_rank()
    root, output = Path(args.output_dir), Path(args.output_dir)/args.arm
    if dist_utils.is_main_process():
        output.mkdir(exist_ok=False)
        write_json(output/'status.json', dict(status='initializing', arm=args.arm))
    torch.distributed.barrier()
    cfg, raw_model, provenance = build_model(args.config, args.checkpoint)
    set_arm(raw_model, args.arm)
    selected = configure_trainable(raw_model)
    keys = tuple(selected)
    source = {key: p.detach().cpu().clone() for key, p in selected.items()}
    frozen = snapshot_frozen(raw_model, keys)
    if cfg.sync_bn:
        raw_model = nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)
    raw_model.to(device)
    selected = configure_trainable(raw_model)
    criterion = cfg.criterion.to(device)
    guard_raw_losses(getattr(criterion, 'base_criterion', criterion))
    postprocessor = cfg.postprocessor.to(device)
    train_loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
    val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    if len(train_loader) != 404 or len(train_loader.dataset) != 6471 or len(val_loader.dataset) != 548:
        raise ValueError('Expected original dataset and train16/val32 protocol')
    for loader, offset in ((train_loader, 0), (val_loader, 100000)):
        loader.generator = torch.Generator().manual_seed(offset+rank)
        loader.sampler.seed = offset
    initial = json.loads((root/'initial_comparison.json').read_text())
    if not initial['passed']:
        raise ValueError('Initial paired evaluation must pass first')
    reference_deviations(initial['metrics']['control'], provenance['expected_metrics'])
    model = dist_utils.warp_model(raw_model, find_unused_parameters=False)
    probe = preflight(model, criterion, train_loader, selected, source, frozen, device)
    if dist_utils.is_main_process():
        write_json(output/'preflight.json', probe)
    # Both arms start formal training with the same fresh random states and data order.
    dist_utils.setup_seed(0)
    train_loader.generator.manual_seed(rank)
    val_loader.generator.manual_seed(100000+rank)
    optimizer = optimizer_for(selected)
    scaler = torch.cuda.amp.GradScaler(init_scale=256., growth_interval=10000)
    ema = TrainableEMA(raw_model, keys, decay=.99)
    provenance.update(arm=args.arm, first_g5_enabled=args.arm == 'control', epochs=3,
        seed=0, absolute_data_epochs=[90, 91, 92], trainable_keys=list(keys),
        trainable_parameters=sum(p.numel() for p in selected.values()), new_parameters=0,
        objective='all_original_weighted_losses', original_matching_and_detach=True,
        optimizer_restored=False, bn_policy='eval', all_other_tensors_frozen=True,
        total_batch_size=16, validation_total_batch_size=32, world_size=8,
        learning_rate=1e-5, lr_schedule='constant', weight_decay=1.25e-4,
        clip_max_norm=.1, amp_init_scale=256., amp_growth_interval=10000, ema_decay=.99,
        primary_endpoint='epoch3 model; paired difference', initial_metrics=initial['metrics'][args.arm])
    if dist_utils.is_main_process():
        write_json(output/'provenance.json', provenance)
        print(json.dumps(dict(arm=args.arm, trainable_parameters=provenance['trainable_parameters'],
                              preflight_passed=True)), flush=True)
    updates, skipped, trace = 0, 0, []
    for epoch in range(3):
        started, absolute_epoch = time.monotonic(), 90+epoch
        train_loader.set_epoch(absolute_epoch)
        train_loader.sampler.set_epoch(absolute_epoch)
        set_head_training_mode(model)
        criterion.train()
        loss_sums, norm_sums, clipped = {}, {'sampler': 0., 'first_decoder': 0.}, 0
        for step, (samples, targets) in enumerate(train_loader):
            trace.append(dict(epoch=epoch+1, step=step+1, size=list(samples.shape[-2:]),
                              image_ids=[int(t['image_id'].item()) for t in targets]))
            samples, targets = to_device(samples, targets, device)
            optimizer.zero_grad(set_to_none=True)
            losses, objective = losses_for(model, criterion, samples, targets, step, absolute_epoch)
            scaler.scale(objective).backward()
            scaler.unscale_(optimizer)
            norms = gradients(selected)
            norm = float(torch.nn.utils.clip_grad_norm_(list(selected.values()), .1))
            if not math.isfinite(norm):
                raise RuntimeError('Nonfinite gradient norm')
            clipped += int(norm > .1)
            stepped = step_optimizer(scaler, optimizer, ema, model)
            updates += int(stepped)
            skipped += int(not stepped)
            if not stepped:
                raise RuntimeError('AMP skipped update; paired protocol requires equal real budgets')
            for key, value in dist_utils.reduce_dict(losses).items():
                loss_sums[key] = loss_sums.get(key, 0.) + float(value.detach())
            for key, value in norms.items():
                norm_sums[key] += value
            if dist_utils.is_main_process() and (step == 0 or (step+1) % 100 == 0):
                print(json.dumps(dict(arm=args.arm, epoch=epoch+1, step=step+1,
                    loss=float(objective.detach()), optimizer_updates=updates, skipped_updates=skipped,
                    gradient_norm=norm, group_gradient_norms=norms)), flush=True)
        counts = dist_utils.all_gather((updates, skipped, ema.updates))
        if any(count != (404*(epoch+1), 0, 404*(epoch+1)) for count in counts):
            raise RuntimeError('Paired optimizer budgets diverged')
        assert_frozen_unchanged(raw_model, frozen, keys)
        assert_frozen_unchanged(ema.module, frozen, keys)
        raw_metrics = evaluate_model(raw_model, criterion, postprocessor, val_loader,
                                     cfg.evaluator, device, absolute_epoch)
        ema_metrics = evaluate_model(ema.module, criterion, postprocessor, val_loader,
                                     cfg.evaluator, device, absolute_epoch)
        record = dict(epoch=epoch, completed_epochs=epoch+1, data_epoch=absolute_epoch, arm=args.arm,
            raw_metrics=raw_metrics, metrics=ema_metrics, optimizer_updates=updates,
            skipped_updates=skipped, ema_updates=ema.updates, frozen_unchanged=True,
            group_gradient_norm_means={key: value/404 for key, value in norm_sums.items()},
            clipped_steps=clipped, elapsed_seconds=time.monotonic()-started,
            raw_minus_initial_pp=difference(raw_metrics, initial['metrics'][args.arm]),
            train={key: value/404 for key, value in loss_sums.items()})
        if dist_utils.is_main_process():
            checkpoint = dict(checkpoint_role='first_g5_replacement', arm=args.arm,
                first_g5_enabled=args.arm == 'control', model=raw_model.state_dict(),
                ema=ema.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                raw_metrics=raw_metrics, metrics=ema_metrics, epoch=epoch, completed_epochs=epoch+1,
                source_checkpoint=provenance['checkpoint'], source_component='model',
                trainable_keys=list(keys), objective=provenance['objective'],
                optimizer_updates=updates, skipped_updates=skipped)
            torch.save(checkpoint, output/f'epoch{epoch+1}.pth')
            with (output/'metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(record, allow_nan=False)+'\n')
            write_json(output/'status.json', dict(record, status='completed' if epoch == 2 else 'training'))
        torch.distributed.barrier()
    write_json(output/f'input_trace_rank{rank}.json', trace)
    torch.distributed.barrier()
    if args.arm == 'replacement':
        reference = json.loads((root/'control'/f'input_trace_rank{rank}.json').read_text())
        if reference != trace:
            raise RuntimeError('Paired training image IDs / scales differ')
    if dist_utils.is_main_process():
        print(json.dumps(dict(arm=args.arm, status='completed', optimizer_updates=updates)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--phase', choices=('initial', 'train', 'final'), required=True)
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    dist_utils.setup_distributed(seed=0)
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Expected a single eight-GPU node')
        device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
        if args.phase == 'train':
            if args.arm is None:
                raise ValueError('Training requires an arm')
            train_arm(args, device)
        else:
            paired_evaluation(args, device)
    except BaseException as error:
        failed = True
        if dist_utils.is_main_process():
            write_json(Path(args.output_dir)/f'failure_{args.phase}_{args.arm or "pair"}.json',
                       dict(error=f'{type(error).__name__}: {error}'))
        raise
    finally:
        if failed:
            torch.distributed.destroy_process_group()
        else:
            gc.collect()
            dist_utils.cleanup()


if __name__ == '__main__':
    main()
