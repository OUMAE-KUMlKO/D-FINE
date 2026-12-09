#!/usr/bin/env python3
"""Three-epoch direct versus projected instance supervision with unchanged inference."""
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
from tools.query_projection_experiment import (
    ARMS, PROJECTION_PREFIX, ProjectionPairCapture, receiver_parameters,
    build_model, clip_groups, configure_trainable, load_experiment_state,
    load_control_reference, optimizer_for, set_arm)
from tools.query_instance_experiment import build_model as build_native_model
from tools.query_instance_projection import InstanceProjection, detector_state, project_features
from tools.probe_query_attention import scaled_localization_gradients
from tools.query_instance_features import InstanceFeatureCapture, instance_feature_loss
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
    if dist_utils.is_main_process():
        write_json(root/f'{name}_comparison.json', report)
        with gzip.open(root/f'{name}_pairs.json.gz', 'wt') as handle:
            json.dump(records, handle, allow_nan=False)
        print(json.dumps(dict(phase=name, metrics=metrics, delta_pp=report['delta_pp'])), flush=True)


def paired_evaluation(args, device):
    root = Path(args.output_dir)
    cfg, model, provenance = build_model(args.config, args.checkpoint)
    canonical = model.instance_projection
    if args.phase == 'final':
        checkpoint = torch.load(root/'projected'/'epoch3.pth', map_location='cpu', weights_only=False)
        load_experiment_state(model, checkpoint, 'projected')
        canonical = InstanceProjection()
        canonical.load_state_dict({key[len(PROJECTION_PREFIX):]: value
            for key, value in checkpoint['model'].items() if key.startswith(PROJECTION_PREFIX)}, strict=True)
        del checkpoint
    model.float().to(device).eval().requires_grad_(False)
    criterion = cfg.criterion.to(device).eval()
    postprocessor = cfg.postprocessor.to(device)
    loader = DiagnosticLoader(dist_utils.warp_loader(cfg.val_dataloader, shuffle=False))
    capture = ProjectionPairCapture(loader, criterion.matcher, canonical, initial=args.phase == 'initial')
    capture.require_equal_predictions = args.phase == 'initial'
    provenance['diagnostic_projection'] = ('projected epoch3 raw, shared and frozen'
        if args.phase == 'final' else 'shared seed0 initial projection')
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

    # Reuse the completed no-instance-loss control as a secondary comparison.
    capture = ProjectionPairCapture(loader, criterion.matcher, canonical, initial=False)
    comparison = {}
    for index, label in enumerate(('control', 'projected')):
        path = Path(args.control_reference) if label == 'control' else root/'projected'/'epoch3.pth'
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        expected = (load_control_reference(model, checkpoint) if label == 'control'
                    else load_experiment_state(model, checkpoint, 'projected'))
        del checkpoint
        capture.second = bool(index)
        with capture.attached(model):
            comparison[label] = evaluate_model(model, criterion, postprocessor, loader, cfg.evaluator, device, 92)
        reference_deviations(comparison[label], expected)
    write_pair(root, 'control', capture, comparison, dict(provenance,
        control_reference=args.control_reference, control_retrained=False), ('control', 'projected'))

    # Remove the training-only head and strictly load the native 1272-tensor detector.
    state = {key: value.detach().cpu().clone() for key, value in detector_state(model.state_dict()).items()}
    if len(state) != 1272:
        raise ValueError('Detector export must contain exactly the 1272 native tensors')
    del model
    gc.collect()
    torch.cuda.empty_cache()
    _, native, _ = build_native_model(args.config, args.checkpoint)
    native.float().to(device).eval().requires_grad_(False)
    capture = ProjectionPairCapture(loader, criterion.matcher, canonical, initial=False)
    comparison = {}
    for index, label in enumerate(('source', 'projected')):
        if label == 'projected':
            native.load_state_dict(state, strict=True)
        capture.second = bool(index)
        with capture.attached(native):
            comparison[label] = evaluate_model(native, criterion, postprocessor, loader, cfg.evaluator, device, 92)
        reference_deviations(comparison[label], provenance['expected_metrics']
                             if label == 'source' else metrics['projected'])
    write_pair(root, 'source', capture, comparison, dict(provenance,
        exported_native_detector=True, strict_export_load=True), ('source', 'projected'))
    if dist_utils.is_main_process():
        torch.save(dict(model=state, raw_metrics=comparison['projected'],
            checkpoint_role='query_projection_detector_export', source_component='model',
            source_checkpoint=str(root/'projected'/'epoch3.pth'), projection_removed=True,
            strict_native_load_passed=True, full_validation_metrics_reproduced=True),
            root/'projected'/'detector_epoch3.pth')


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


def normalize_instance_sum(loss_sum, count):
    count = count.detach().clone().float()
    world = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world = torch.distributed.get_world_size()
        torch.distributed.all_reduce(count)
    return loss_sum / (count.clamp_min(1) / world), count


def choose_instance_weight(records):
    detector = sum(row['detector_norm'] for row in records)
    instance = sum(row['instance_norm'] for row in records)
    if not records or not math.isfinite(detector + instance) or min(detector, instance) <= 0:
        raise ValueError('Calibration requires finite nonzero detection and instance gradients')
    return .1 * detector / instance


def supervision_for(raw, capture, clean, targets, assignments):
    early, late = capture.early, capture.late
    arguments = (clean['pre_outputs'], clean, targets, assignments['early'], assignments['final'])
    if raw.query_projection_arm == 'projected':
        projected = project_features(raw.instance_projection, early, late)
        total, count, stats = instance_feature_loss(*projected, *arguments)
        with torch.no_grad():
            _, _, raw_stats = instance_feature_loss(early.detach(), late.detach(), *arguments)
    elif raw.query_projection_arm == 'direct':
        total, count, stats = instance_feature_loss(early, late, *arguments)
        raw_stats = stats
    else:
        raise ValueError('Unknown instance supervision space')
    return total, count, stats, raw_stats


def losses_for(model, criterion, samples, targets, step, epoch, instance_weight=0.):
    capture = InstanceFeatureCapture()
    with capture.attached(dist_utils.de_parallel(model)), torch.cuda.amp.autocast():
        predictions = model(samples, targets=targets)
    with torch.cuda.amp.autocast(enabled=False):
        clean = criterion_inputs(predictions)
        assignments = {}
        def collect(_module, args, output):
            boxes = args[0].get('pred_boxes')
            for label, expected in (('early', clean['pre_outputs']['pred_boxes']),
                                    ('final', clean['pred_boxes'])):
                if boxes is expected:
                    assignments[label] = output['indices']
        handle = criterion.matcher.register_forward_hook(collect)
        try:
            losses = criterion(clean, targets, epoch=epoch, step=step,
                               global_step=(epoch-90)*404+step, epoch_step=404)
        finally:
            handle.remove()
        if set(assignments) != {'early', 'final'}:
            raise RuntimeError('Native matcher did not expose both pre and final assignments')
        require_finite(losses, 'criterion_losses')
        detector_loss = sum(losses.values())
        total, count, stats, raw_stats = supervision_for(
            dist_utils.de_parallel(model), capture, clean, targets, assignments)
        instance_loss, global_count = normalize_instance_sum(total, count)
        require_finite({'instance_loss': instance_loss}, 'instance_loss')
        losses['loss_instance'] = instance_weight * instance_loss
        objective = detector_loss + losses['loss_instance'] if instance_weight else detector_loss
    capture.clear()
    return predictions, losses, objective, dict(detector_loss=detector_loss,
        instance_loss=instance_loss, global_count=global_count, stats=stats, raw_stats=raw_stats)


def signature(predictions, losses, gradients):
    return dict(predictions={key: predictions[key].detach().cpu().clone()
                             for key in ('pred_logits', 'pred_boxes')},
                losses={key: value.detach().cpu().clone() for key, value in losses.items()
                        if key != 'loss_instance'},
                decoder_gradients={key: value.detach().cpu().clone() for key, value in gradients.items()})


def global_gradients(loss, selected, scaler):
    gradients, _ = scaled_localization_gradients(loss, selected, scaler)
    for key, gradient in gradients.items():
        if gradient is None or not torch.isfinite(gradient).all():
            raise RuntimeError(f'Missing/nonfinite diagnostic gradient: {key}')
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(gradient)
            gradient.div_(dist_utils.get_world_size())
    return gradients


def gradient_relation(detector, instance):
    d2 = sum(value.square().sum() for value in detector.values())
    i2 = sum(value.square().sum() for value in instance.values())
    dot = sum((detector[key]*instance[key]).sum() for key in detector)
    dn, inn = float(d2.sqrt()), float(i2.sqrt())
    return dict(detector_norm=dn, instance_norm=inn,
                cosine=float(dot/(d2*i2).sqrt().clamp_min(1e-20)))


def calibrate_arm(args, arm, device):
    cfg, model, raw, selected, frozen, criterion, loader, val, provenance = training_components(args, arm, device)
    receiver = receiver_parameters(selected)
    scaler = torch.cuda.amp.GradScaler(init_scale=256., growth_interval=10000)
    set_head_training_mode(raw)
    criterion.train()
    loader.set_epoch(90)
    loader.sampler.set_epoch(90)
    records = []
    iterator = iter(loader)
    for step in range(4):
        samples, targets = to_device(*next(iterator), device)
        # Diagnostic gradients use the raw model and explicit distributed reduction.
        predictions, losses, objective, extra = losses_for(raw, criterion, samples, targets, step, 90)
        detector = global_gradients(extra['detector_loss'], receiver, scaler)
        instance = global_gradients(extra['instance_loss'], receiver, scaler)
        row = gradient_relation(detector, instance)
        row.update(step=step+1, eligible_anchors=int(extra['global_count']))
        records.append(row)
        del predictions, losses, objective, extra, samples, targets, detector, instance
    coefficient = choose_instance_weight(records)
    assert_frozen_unchanged(raw, frozen, selected)
    return dict(instance_weight=coefficient, records=records)


def calibrate(args, device):
    arms = {}
    for arm in ARMS:
        arms[arm] = calibrate_arm(args, arm, device)
        gc.collect()
        torch.cuda.empty_cache()
    if [row['eligible_anchors'] for row in arms['direct']['records']] != [
            row['eligible_anchors'] for row in arms['projected']['records']]:
        raise ValueError('Initial calibration cohorts differ between arms')
    if dist_utils.is_main_process():
        report = dict(passed=True, arms=arms, target_gradient_fraction=.1,
            calibration_parameters='shared first-layer receiver only; projection excluded',
            training_batches_per_arm=4, optimizer_updates=0, uses_validation_metrics=False)
        write_json(Path(args.output_dir)/'calibration.json', report)
        print(json.dumps(dict(phase='calibration', **report)), flush=True)
    torch.distributed.barrier()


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
    ema = TrainableEMA(raw, selected, decay=.99)
    weight = json.loads((Path(args.output_dir)/'calibration.json').read_text())['arms'][arm]['instance_weight']
    receiver = receiver_parameters(selected)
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
        predictions, losses, objective, extra = losses_for(model, criterion, samples, targets, step, 90, weight)
        detector = global_gradients(extra['detector_loss'], receiver, scaler)
        instance = global_gradients(extra['instance_loss'], selected, scaler)
        relation = gradient_relation(detector, {key: instance[key] for key in receiver})
        if arm == 'projected':
            relation['projection_norm'] = float(sum(value.square().sum() for key, value in
                instance.items() if key.startswith(PROJECTION_PREFIX)).sqrt())
            if relation['projection_norm'] <= 0:
                raise RuntimeError('Projection received no instance gradient')
        if relation['instance_norm'] <= 0 or int(extra['global_count']) <= 0:
            raise RuntimeError('Instance supervision has no active samples or receiver gradient')
        relation['weighted_norm_ratio'] = weight*relation['instance_norm']/relation['detector_norm']
        if step == 0:
            initial_signature = signature(predictions, losses, detector)
        scaler.scale(objective).backward()
        scaler.unscale_(optimizer)
        norms = clip_groups(selected)
        if any(p.grad is not None for key, p in raw.named_parameters() if key not in selected):
            raise RuntimeError('A frozen parameter received a gradient')
        if not step_optimizer(scaler, optimizer, ema, model):
            raise RuntimeError('AMP skipped a preflight update')
        records.append(dict(step=step+1, loss=float(objective.detach()), group_gradient_norms=norms,
            instance_gradient=relation, eligible_anchors=int(extra['global_count']), actual_update=True))
        del predictions, losses, objective, extra, samples, targets, detector, instance
    changes = {key: float((p.detach().cpu()-source[key]).abs().max()) for key, p in selected.items()}
    if not any(changes[key] > 0 for key in receiver):
        raise RuntimeError('First-layer receiver did not actually update')
    if arm == 'projected' and not any(value > 0 for key, value in changes.items()
                                       if key.startswith(PROJECTION_PREFIX)):
        raise RuntimeError('Training projection did not actually update')
    assert_frozen_unchanged(raw, frozen, selected)
    return dict(passed=True, arm=arm, steps=records, parameter_max_abs_changes=changes,
                frozen_and_bn_unchanged=True, transient_updates_discarded=True,
                input_trace=traces, trainable_parameters=sum(p.numel() for p in selected.values())), initial_signature


def paired_preflight(args, device):
    initial = json.loads((Path(args.output_dir)/'initial_comparison.json').read_text())
    if not initial['passed']:
        raise ValueError('Initial full validation must pass before preflight')
    reports, signatures = {}, {}
    for arm in ARMS:
        reports[arm], signatures[arm] = preflight_arm(args, arm, device)
        gc.collect()
        torch.cuda.empty_cache()
    if reports['direct']['input_trace'] != reports['projected']['input_trace']:
        raise ValueError('Preflight input images/scales differ between arms')
    comparison = compare_initial_signatures(signatures['direct'], signatures['projected'])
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
    calibration = json.loads((root/'calibration.json').read_text())
    weight = calibration['arms'][args.arm]['instance_weight']
    provenance.update(arm=args.arm, instance_loss_enabled=True, projection_supervision=args.arm == 'projected', epochs=3,
        instance_weight=weight, calibration=calibration, seed=0, absolute_data_epochs=[90, 91, 92], trainable_keys=list(keys),
        trainable_parameters=sum(p.numel() for p in selected.values()),
        objective='all_original_weighted_losses_plus_instance_in_selected_space', original_matching_and_detach=True,
        optimizer_restored=False, scaler_restored=False, ema_rebuilt=True, bn_policy='eval',
        all_other_tensors_frozen=True, total_batch_size=16, validation_total_batch_size=32,
        world_size=8, learning_rates={group['name']: group['lr'] for group in optimizer.param_groups},
        lr_schedule='constant', weight_decay=1.25e-4, clip_max_norm_per_group=.1,
        amp_init_scale=256., amp_growth_interval=10000, ema_decay=.99,
        primary_endpoint='epoch3 model; projected minus direct', initial_metrics=initial['metrics'][args.arm])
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
        loss_sums, norm_sums, clipped, feature_sums, raw_feature_sums = {}, {}, {}, {}, {}
        for step, (samples, targets) in enumerate(train):
            if tuple(samples.shape[-2:]) != (640, 640):
                raise ValueError('Matched training must stay at 640x640')
            trace.append(dict(epoch=epoch+1, step=step+1, size=list(samples.shape[-2:]),
                              image_ids=[int(t['image_id'].item()) for t in targets]))
            samples, targets = to_device(samples, targets, device)
            optimizer.zero_grad(set_to_none=True)
            predictions, losses, objective, extra = losses_for(model, criterion, samples, targets,
                                                                step, absolute_epoch, weight)
            for key, value in extra['stats'].items():
                feature_sums[key] = feature_sums.get(key, 0.) + value.detach()
            for key, value in extra['raw_stats'].items():
                raw_feature_sums[key] = raw_feature_sums.get(key, 0.) + value.detach()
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
            del predictions, losses, objective, extra, samples, targets
        feature_totals = {key: float(value)*dist_utils.get_world_size() for key, value in
                          dist_utils.reduce_dict(feature_sums).items()}
        raw_feature_totals = {key: float(value)*dist_utils.get_world_size() for key, value in
                              dist_utils.reduce_dict(raw_feature_sums).items()}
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
            clipped_steps_per_group=clipped, instance_feature_totals=feature_totals,
            instance_feature_dimension=64 if args.arm == 'projected' else 256,
            raw_feature_totals=raw_feature_totals, elapsed_seconds=time.monotonic()-started,
            raw_minus_initial_pp=difference(raw_metrics, initial['metrics'][args.arm]),
            train={key: value/404 for key, value in loss_sums.items()})
        if dist_utils.is_main_process():
            checkpoint = dict(checkpoint_role='query_projection_pair', arm=args.arm,
                first_g5_enabled=True, instance_loss_enabled=True, projection_supervision=args.arm == 'projected',
                model=raw.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                scaler=scaler.state_dict(), raw_metrics=raw_metrics, metrics=ema_metrics,
                epoch=epoch, completed_epochs=epoch+1, source_checkpoint=provenance['checkpoint'],
                source_component='model', instance_weight=weight, trainable_keys=list(keys), objective=provenance['objective'],
                optimizer_updates=updates, skipped_updates=skipped)
            torch.save(checkpoint, output/f'epoch{epoch+1}.pth')
            with (output/'metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(record, allow_nan=False)+'\n')
            write_json(output/'status.json', dict(record, status='completed' if epoch == 2 else 'training'))
        torch.distributed.barrier()
    write_json(output/f'input_trace_rank{rank}.json', trace)
    torch.distributed.barrier()
    if args.arm == 'projected':
        reference = json.loads((root/'direct'/f'input_trace_rank{rank}.json').read_text())
        if reference != trace:
            raise RuntimeError('Paired training image IDs/scales differ')
    if dist_utils.is_main_process():
        print(json.dumps(dict(arm=args.arm, status='completed', optimizer_updates=updates)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--control-reference', required=True)
    parser.add_argument('--phase', choices=('initial', 'calibrate', 'preflight', 'train', 'final'), required=True)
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
        elif args.phase == 'calibrate':
            calibrate(args, device)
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
