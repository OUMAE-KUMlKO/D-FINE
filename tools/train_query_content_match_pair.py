#!/usr/bin/env python3
"""Three-epoch matched first-layer receiver adaptation with sampled-content matching."""
import argparse
import gc
import gzip
import json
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
from tools.query_content_match_experiment import (
    ARMS, DECODER_PREFIX, HEAD_PREFIX, HEAD_SHAPES, OUTPUT_WEIGHT, ContentPairCapture,
    build_model, clip_groups, configure_trainable, load_experiment_state, optimizer_for, set_arm)
from tools.probe_query_attention import scaled_localization_gradients
from tools.run_first_g5_replacement import to_device
from tools.train_boundary_query import criterion_inputs, guard_raw_losses, require_finite, write_json
from tools.train_pre_reference_grad import reference_deviations, set_head_training_mode
from tools.train_sampling_g5_gate import (
    TrainableEMA, assert_frozen_unchanged, evaluate_model, snapshot_frozen)
from tools.train_tangent_sampling import step_optimizer


def difference(after, before):
    return [100*(a-b) for a, b in zip(metric_vector(after), metric_vector(before))]


def write_pair(root, name, capture, metrics, provenance, labels):
    report, records = capture.result()
    report.update(phase=name, metrics=metrics, delta_pp=difference(metrics[labels[1]], metrics[labels[0]]),
                  comparison=f'{labels[1]} minus {labels[0]}; common C-coarse Hungarian pairs',
                  checkpoint_load=provenance, precision='FP32', total_batch_size=32)
    if name == 'content_onoff':
        report['interpretation'] = 'Instantaneous content dependency; OFF retains the adapted first-layer receiver'
    if dist_utils.is_main_process():
        write_json(root/f'{name}_comparison.json', report)
        with gzip.open(root/f'{name}_pairs.json.gz', 'wt') as handle:
            json.dump(records, handle, allow_nan=False)
        print(json.dumps(dict(phase=name, metrics=metrics, delta_pp=report['delta_pp'])), flush=True)


def paired_evaluation(args, device):
    root = Path(args.output_dir)
    cfg, model, provenance = build_model(args.config, args.checkpoint)
    model.float().to(device).eval().requires_grad_(False)
    criterion = cfg.criterion.to(device).eval()
    postprocessor = cfg.postprocessor.to(device)
    loader = DiagnosticLoader(dist_utils.warp_loader(cfg.val_dataloader, shuffle=False))
    capture = ContentPairCapture(loader, criterion.matcher, initial=args.phase == 'initial')
    capture.require_equal_predictions = args.phase == 'initial'
    metrics = {}
    for index, arm in enumerate(ARMS):
        if args.phase == 'final':
            checkpoint = torch.load(root/arm/'epoch3.pth', map_location='cpu', weights_only=False)
            expected = load_experiment_state(model, checkpoint, arm)
            del checkpoint
        else:
            set_arm(model, arm)
            expected = provenance['expected_metrics']
        capture.second = bool(index)
        with capture.attached(model):
            metrics[arm] = evaluate_model(model, criterion, postprocessor, loader, cfg.evaluator, device, 92)
        reference_deviations(metrics[arm], expected)
    write_pair(root, args.phase, capture, metrics, provenance, ARMS)
    if args.phase != 'final':
        return
    capture = ContentPairCapture(loader, criterion.matcher, initial=False)
    dependency_metrics = {}
    for index, label in enumerate(('off', 'on')):
        set_arm(model, 'content' if index else 'control')
        capture.second = bool(index)
        with capture.attached(model):
            dependency_metrics[label] = evaluate_model(model, criterion, postprocessor, loader,
                                                       cfg.evaluator, device, 92)
    reference_deviations(dependency_metrics['on'], metrics['content'])
    write_pair(root, 'content_onoff', capture, dependency_metrics, provenance, ('off', 'on'))


def training_components(args, arm, device):
    dist_utils.setup_seed(0)
    cfg, raw, provenance = build_model(args.config, args.checkpoint)
    selected = configure_trainable(raw, arm)
    frozen = snapshot_frozen(raw, selected)
    if cfg.sync_bn:
        raw = nn.SyncBatchNorm.convert_sync_batchnorm(raw)
    raw.to(device)
    selected = configure_trainable(raw, arm)
    criterion = cfg.criterion.to(device)
    guard_raw_losses(getattr(criterion, 'base_criterion', criterion))
    train = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
    val = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    if len(train) != 404 or len(train.dataset) != 6471 or len(val.dataset) != 548:
        raise ValueError('Expected original 6471/548 datasets and train16/val32 protocol')
    rank = dist_utils.get_rank()
    for loader, offset in ((train, 0), (val, 100000)):
        loader.generator = torch.Generator().manual_seed(offset+rank)
        loader.sampler.seed = offset
    model = dist_utils.warp_model(raw, find_unused_parameters=False)
    return cfg, model, raw, selected, frozen, criterion, train, val, provenance


def losses_for(model, criterion, samples, targets, step, epoch):
    with torch.cuda.amp.autocast():
        predictions = model(samples, targets=targets)
    with torch.cuda.amp.autocast(enabled=False):
        losses = criterion(criterion_inputs(predictions), targets, epoch=epoch, step=step,
                           global_step=(epoch-90)*404+step, epoch_step=404)
        require_finite(losses, 'criterion_losses')
        objective = sum(losses.values())
    return predictions, losses, objective


def signature(predictions, losses, selected):
    return dict(predictions={key: predictions[key].detach().cpu().clone()
                             for key in ('pred_logits', 'pred_boxes')},
                losses={key: value.detach().cpu().clone() for key, value in losses.items()},
                decoder_gradients={key: p.grad.detach().cpu().clone() for key, p in selected.items()
                                   if key.startswith(DECODER_PREFIX) and not key.startswith(HEAD_PREFIX)})


def compare_initial_signatures(control, content):
    maximums = {}
    for group in control:
        if set(control[group]) != set(content[group]):
            raise ValueError(f'Initial {group} keys differ')
        maximums[group] = 0.
        for key, before in control[group].items():
            after = content[group][key]
            maximums[group] = max(maximums[group], float((after-before).abs().max()))
            equal = (torch.equal(after, before) if group != 'decoder_gradients'
                     else torch.allclose(after, before, atol=1e-7, rtol=1e-5))
            if not equal:
                raise ValueError(f'Initial paired {group} differs: {key}')
    return maximums


def preflight_arm(args, arm, device):
    cfg, model, raw, selected, frozen, criterion, loader, val, provenance = training_components(args, arm, device)
    source = {key: p.detach().cpu().clone() for key, p in selected.items()}
    optimizer = optimizer_for(selected)
    scaler = torch.cuda.amp.GradScaler(init_scale=256., growth_interval=10000)
    # This EMA is deliberately discarded with the entire two-update probe instance.
    ema = TrainableEMA(raw, selected, decay=.99)
    set_head_training_mode(model)
    criterion.train()
    loader.set_epoch(90)
    loader.sampler.set_epoch(90)
    iterator, records, initial_signature, traces = iter(loader), [], None, []
    for step in range(2):
        samples, targets = next(iterator)
        traces.append(dict(image_ids=[int(t['image_id'].item()) for t in targets], size=list(samples.shape[-2:])))
        samples, targets = to_device(samples, targets, device)
        optimizer.zero_grad(set_to_none=True)
        predictions, losses, objective = losses_for(model, criterion, samples, targets, step, 90)
        localization_norms = {}
        if arm == 'content':
            localization = losses['loss_bbox'] + losses['loss_giou']
            grads, diagnostic = scaled_localization_gradients(localization,
                {key: selected[key] for key in HEAD_SHAPES}, scaler)
            for key, gradient in grads.items():
                if gradient is None or not torch.isfinite(gradient).all():
                    raise RuntimeError(f'Missing/nonfinite final localization gradient: {key}')
                norm = float(gradient.norm())
                localization_norms[key] = norm
                if norm <= 0:
                    raise RuntimeError(f'Expected nonzero localization gradient: {key}, step{step+1}')
        scaler.scale(objective).backward()
        scaler.unscale_(optimizer)
        if step == 0:
            initial_signature = signature(predictions, losses, selected)
        norms = clip_groups(selected)
        if any(value <= 0 for value in norms.values()):
            raise RuntimeError('Every active parameter group must receive a nonzero gradient')
        if any(p.grad is not None for key, p in raw.named_parameters() if key not in selected):
            raise RuntimeError('A frozen parameter received a gradient')
        if not step_optimizer(scaler, optimizer, ema, model):
            raise RuntimeError('AMP skipped a preflight update')
        records.append(dict(step=step+1, loss=float(objective.detach()), group_gradient_norms=norms,
                            final_localization_gradient_norms=localization_norms, actual_update=True))
        del predictions, losses, objective, samples, targets
    del iterator
    changes = {key: float((p.detach().cpu()-source[key]).abs().max()) for key, p in selected.items()}
    if not any(value > 0 for key, value in changes.items() if key.startswith(DECODER_PREFIX) and not key.startswith(HEAD_PREFIX)):
        raise RuntimeError('First-layer receiver did not actually update')
    if arm == 'content' and any(changes[key] <= 0 for key in HEAD_SHAPES):
        raise RuntimeError('Each content tensor must update within two steps')
    assert_frozen_unchanged(raw, frozen, selected)
    report = dict(passed=True, arm=arm, steps=records, parameter_max_abs_changes=changes,
                  frozen_and_bn_unchanged=True, transient_updates_discarded=True,
                  input_trace=traces, trainable_parameters=sum(p.numel() for p in selected.values()))
    return report, initial_signature


def paired_preflight(args, device):
    initial = json.loads((Path(args.output_dir)/'initial_comparison.json').read_text())
    if not initial['passed']:
        raise ValueError('Initial full validation must pass before preflight')
    reports, signatures = {}, {}
    for arm in ARMS:
        reports[arm], signatures[arm] = preflight_arm(args, arm, device)
        gc.collect()
        torch.cuda.empty_cache()
    if reports['control']['input_trace'] != reports['content']['input_trace']:
        raise ValueError('Preflight input images/scales differ between arms')
    comparison = compare_initial_signatures(signatures['control'], signatures['content'])
    report = dict(passed=True, arms=reports, initial_max_abs_differences=comparison,
                  both_probes_before_formal_training=True, fresh_process_required_for_training=True)
    rank = dist_utils.get_rank()
    write_json(Path(args.output_dir)/f'preflight_rank{rank}.json', report)
    gathered = dist_utils.all_gather(dict(rank=rank, passed=True, differences=comparison))
    if dist_utils.is_main_process():
        write_json(Path(args.output_dir)/'preflight.json', dict(report, ranks=gathered))
        print(json.dumps(dict(phase='preflight', passed=True, ranks=gathered)), flush=True)


def train_arm(args, device):
    root, rank = Path(args.output_dir), dist_utils.get_rank()
    output = root/args.arm
    initial = json.loads((root/'initial_comparison.json').read_text())
    probe = json.loads((root/'preflight.json').read_text())
    if not initial['passed'] or not probe['passed'] or len(probe['ranks']) != 8:
        raise ValueError('Both full initialization passes and both distributed preflights must pass first')
    if dist_utils.is_main_process():
        output.mkdir(exist_ok=False)
        write_json(output/'status.json', dict(status='initializing', arm=args.arm))
    torch.distributed.barrier()
    cfg, model, raw, selected, frozen, criterion, train, val, provenance = training_components(args, args.arm, device)
    postprocessor = cfg.postprocessor.to(device)
    reference_deviations(initial['metrics'][args.arm], provenance['expected_metrics'])
    optimizer = optimizer_for(selected)
    scaler = torch.cuda.amp.GradScaler(init_scale=256., growth_interval=10000)
    ema = TrainableEMA(raw, selected, decay=.99)
    keys = tuple(selected)
    provenance.update(arm=args.arm, content_match_enabled=args.arm == 'content', epochs=3,
        seed=0, absolute_data_epochs=[90, 91, 92], trainable_keys=list(keys),
        trainable_parameters=sum(p.numel() for p in selected.values()),
        objective='all_original_weighted_losses', original_matching_and_detach=True,
        optimizer_restored=False, scaler_restored=False, ema_rebuilt=True, bn_policy='eval',
        all_other_tensors_frozen=True, total_batch_size=16, validation_total_batch_size=32,
        world_size=8, learning_rates={group['name']: group['lr'] for group in optimizer.param_groups},
        lr_schedule='constant', weight_decay=1.25e-4, clip_max_norm_per_group=.1,
        amp_init_scale=256., amp_growth_interval=10000, ema_decay=.99,
        primary_endpoint='epoch3 model; content minus control', initial_metrics=initial['metrics'][args.arm])
    if dist_utils.is_main_process():
        write_json(output/'provenance.json', provenance)
        print(json.dumps(dict(arm=args.arm, trainable_parameters=provenance['trainable_parameters'],
                              both_preflights_passed=True)), flush=True)
    updates, skipped, trace = 0, 0, []
    for epoch in range(3):
        started, absolute_epoch = time.monotonic(), 90+epoch
        train.set_epoch(absolute_epoch)
        train.sampler.set_epoch(absolute_epoch)
        set_head_training_mode(model)
        criterion.train()
        loss_sums, norm_sums, clipped, content_sums = {}, {}, {}, {}
        for step, (samples, targets) in enumerate(train):
            if tuple(samples.shape[-2:]) != (640, 640):
                raise ValueError('Matched training must stay at 640x640')
            trace.append(dict(epoch=epoch+1, step=step+1, size=list(samples.shape[-2:]),
                              image_ids=[int(t['image_id'].item()) for t in targets]))
            samples, targets = to_device(samples, targets, device)
            optimizer.zero_grad(set_to_none=True)
            predictions, losses, objective = losses_for(model, criterion, samples, targets, step, absolute_epoch)
            if args.arm == 'content':
                stats = raw.decoder.decoder.layers[0].cross_attn.content_match_head.last_stats
                for key, value in stats.items():
                    content_sums[key] = content_sums.get(key, 0.) + value.detach()
            scaler.scale(objective).backward()
            scaler.unscale_(optimizer)
            norms = clip_groups(selected)
            stepped = step_optimizer(scaler, optimizer, ema, model)
            updates += int(stepped)
            skipped += int(not stepped)
            if not stepped:
                raise RuntimeError('AMP skipped update; paired protocol requires equal real budgets')
            for key, value in dist_utils.reduce_dict(losses).items():
                loss_sums[key] = loss_sums.get(key, 0.)+float(value.detach())
            for key, value in norms.items():
                norm_sums[key] = norm_sums.get(key, 0.)+value
                clipped[key] = clipped.get(key, 0)+int(value > .1)
            if dist_utils.is_main_process() and (step == 0 or (step+1) % 100 == 0):
                print(json.dumps(dict(arm=args.arm, epoch=epoch+1, step=step+1,
                    loss=float(objective.detach()), optimizer_updates=updates,
                    skipped_updates=skipped, group_gradient_norms=norms)), flush=True)
            del predictions, losses, objective, samples, targets
        content_means = ({key: float(value)/404 for key, value in
                          dist_utils.reduce_dict(content_sums).items()} if content_sums else {})
        counts = dist_utils.all_gather((updates, skipped, ema.updates))
        if any(count != (404*(epoch+1), 0, 404*(epoch+1)) for count in counts):
            raise RuntimeError('Paired optimizer budgets diverged')
        assert_frozen_unchanged(raw, frozen, keys)
        assert_frozen_unchanged(ema.module, frozen, keys)
        raw_metrics = evaluate_model(raw, criterion, postprocessor, val, cfg.evaluator, device, absolute_epoch)
        ema_metrics = evaluate_model(ema.module, criterion, postprocessor, val, cfg.evaluator, device, absolute_epoch)
        record = dict(epoch=epoch, completed_epochs=epoch+1, data_epoch=absolute_epoch, arm=args.arm,
            raw_metrics=raw_metrics, metrics=ema_metrics, optimizer_updates=updates,
            skipped_updates=skipped, ema_updates=ema.updates, frozen_unchanged=True,
            group_gradient_norm_means={key: value/404 for key, value in norm_sums.items()},
            clipped_steps_per_group=clipped, content_stat_means=content_means, elapsed_seconds=time.monotonic()-started,
            raw_minus_initial_pp=difference(raw_metrics, initial['metrics'][args.arm]),
            train={key: value/404 for key, value in loss_sums.items()})
        if dist_utils.is_main_process():
            checkpoint = dict(checkpoint_role='query_content_match_pair', arm=args.arm,
                first_g5_enabled=True, content_match_enabled=args.arm == 'content',
                model=raw.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                scaler=scaler.state_dict(), raw_metrics=raw_metrics, metrics=ema_metrics,
                epoch=epoch, completed_epochs=epoch+1, source_checkpoint=provenance['checkpoint'],
                source_component='model', trainable_keys=list(keys), objective=provenance['objective'],
                optimizer_updates=updates, skipped_updates=skipped)
            torch.save(checkpoint, output/f'epoch{epoch+1}.pth')
            with (output/'metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(record, allow_nan=False)+'\n')
            write_json(output/'status.json', dict(record, status='completed' if epoch == 2 else 'training'))
        torch.distributed.barrier()
    write_json(output/f'input_trace_rank{rank}.json', trace)
    torch.distributed.barrier()
    if args.arm == 'content':
        reference = json.loads((root/'control'/f'input_trace_rank{rank}.json').read_text())
        if reference != trace:
            raise RuntimeError('Paired training image IDs/scales differ')
    if dist_utils.is_main_process():
        print(json.dumps(dict(arm=args.arm, status='completed', optimizer_updates=updates)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--phase', choices=('initial', 'preflight', 'train', 'final'), required=True)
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
        elif args.phase == 'preflight':
            paired_preflight(args, device)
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
