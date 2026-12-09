#!/usr/bin/env python3
"""Forty-epoch final-box-only sampler training, reproducing the one-epoch pilot first."""
import argparse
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
from tools.evaluate_query_content_ablation import METRIC_TOLERANCE, metric_vector
from tools.train_boundary_query import criterion_inputs, guard_raw_losses, require_finite, write_json
from tools.train_pre_reference_grad import (
    HEAD_WEIGHT, SOURCE_CHECKPOINT, SamplingHeadEMA, assert_base_unchanged, build_model,
    evaluate_model, reference_deviations, set_head_training_mode, snapshot_base, training_objective,
)
from tools.train_tangent_sampling import step_optimizer

FINAL_MATCHING_POLICY = dict(
    backward_matching='Native final-layer one-to-one pairs',
    backward_normalization='Original decoder union query-count mean across ranks',
    native_criterion_unmodified=True)


def epoch_learning_rate(epoch):
    if not 0 <= epoch < 40:
        raise ValueError('Final-sampling epoch must be in [0, 39]')
    if epoch == 0:
        return 1e-5
    if epoch == 39:
        return 1e-6
    return 1e-6 + .5 * (1e-5 - 1e-6) * (1 + math.cos(math.pi * epoch / 39))


def validate_training_protocol(cfg):
    data = cfg.yaml_cfg
    if (cfg.epochs != 40 or data['train_dataloader']['total_batch_size'] != 16
            or data['val_dataloader']['total_batch_size'] != 32
            or data['train_dataloader']['collate_fn']['stop_epoch'] != 72
            or data['train_dataloader']['dataset']['transforms']['policy']['epoch'] != 72):
        raise ValueError('Expected forty epochs, train/val batches16/32 and original stage2 augmentation')


def load_pilot_results(path, source_provenance, objective='final_boxes'):
    if objective not in ('final_boxes', 'final_matched_boxes'):
        raise ValueError('Unsupported final-sampling objective')
    path = Path(path).resolve()
    provenance = json.loads((path/'provenance.json').read_text())
    status = json.loads((path/'status.json').read_text())
    expected = dict(checkpoint_component='ema.module', source_epoch=83,
        trainable_parameters=18432, trainable_keys=[HEAD_WEIGHT], epochs=1,
        objective=objective, pre_reference_grad=False, seed=0, world_size=8,
        absolute_data_epochs=[84], total_batch_size=16, validation_total_batch_size=32,
        learning_rate=1e-5, weight_decay=1.25e-4, clip_max_norm=.1,
        amp_init_scale=256., amp_growth_interval=10000, ema_decay=.99,
        ema_averaged_keys=[HEAD_WEIGHT], bn_policy='eval', optimizer_resume=False,
        augmentation_restarted=False, all_other_parameters_frozen=True,
        criterion_definitions_and_matching_unchanged=True, all_criterion_losses_computed=True)
    if objective == 'final_matched_boxes':
        expected.update(FINAL_MATCHING_POLICY, pre_loss_scale=1., effective_pre_loss_coefficient=0.)
    if any(provenance.get(key) != value for key, value in expected.items()):
        raise ValueError('Pilot protocol differs from the requested source84 final-box-only training')
    if (Path(provenance.get('checkpoint', '')).resolve() != SOURCE_CHECKPOINT
            or Path(source_provenance['checkpoint']).resolve() != SOURCE_CHECKPOINT):
        raise ValueError('Pilot and long run must initialize from the same original source84 EMA')
    expected_status = dict(status='completed', epoch=0, completed_epochs=1, source_epoch=83,
        data_epoch=84, objective=objective, pre_reference_grad=False,
        actual_updates=404, optimizer_updates=404, skipped_updates=0, ema_updates=404,
        learning_rate=1e-5, frozen_base_unchanged=True, bn_buffers_unchanged=True,
        source_restored_matches_source=True)
    if objective == 'final_matched_boxes':
        expected_status.update(FINAL_MATCHING_POLICY, pre_loss_scale=1., effective_pre_loss_coefficient=0.)
    if any(status.get(key) != value for key, value in expected_status.items()):
        raise ValueError('Pilot must be a completed, audited 404-update final-box-only run')
    for metrics in (provenance['expected_metrics'], status['source_restored_metrics']):
        if max(abs(a-b) for a, b in zip(metric_vector(metrics),
                metric_vector(source_provenance['expected_metrics']))) > METRIC_TOLERANCE:
            raise ValueError('Pilot source metrics differ from the loaded source84 EMA')
    for key in ('raw_metrics', 'metrics'):
        metric_vector(status[key])
    if objective == 'final_matched_boxes':
        initial = json.loads((path/'initial_validation.json').read_text())
        if (not initial.get('passed') or not initial.get('frozen_base_unchanged')
                or initial.get('source_epoch') != 83
                or max(abs(a-b) for a,b in zip(metric_vector(initial['metrics']),
                    metric_vector(source_provenance['expected_metrics']))) > METRIC_TOLERANCE):
            raise ValueError('Final-matching pilot initialization did not reproduce source84')
    return dict(path=str(path), provenance=provenance, status=status)


def validate_first_epoch(raw_metrics, ema_metrics, updates, skips, ema_updates, pilot):
    status = pilot['status']
    deviations = {key: [abs(a-b) for a, b in zip(metric_vector(actual), metric_vector(status[key]))]
                  for key, actual in (('raw_metrics', raw_metrics), ('metrics', ema_metrics))}
    maximum = max(value for values in deviations.values() for value in values)
    counts_match = (updates, skips, ema_updates) == (
        status['optimizer_updates'], status['skipped_updates'], status['ema_updates'])
    passed = maximum <= METRIC_TOLERANCE and counts_match
    if not all(dist_utils.all_gather(passed)):
        raise RuntimeError('First epoch failed to reproduce pilot raw/EMA metrics or update counts')
    return dict(passed=True, metric_deviations=deviations, max_metric_deviation=maximum,
                metric_tolerance=METRIC_TOLERANCE, update_counts_match=True,
                optimizer_updates=updates, skipped_updates=skips, ema_updates=ema_updates)


def checkpoint_state(model, ema, optimizer, scaler, epoch, raw_metrics, ema_metrics,
                     provenance, updates, skips, pilot_check, matching_record=None):
    objective = provenance.get('objective', 'final_boxes')
    policy = {key: provenance[key] for key in FINAL_MATCHING_POLICY} if objective == 'final_matched_boxes' else {}
    return dict(checkpoint_role='final_box_sampling_frozen_base_long_training',
        model=dist_utils.de_parallel(model).state_dict(), ema=ema.state_dict(),
        optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
        metrics=ema_metrics, raw_metrics=raw_metrics, epoch=epoch, completed_epochs=epoch+1,
        source_epoch=83, source_completed_epochs=84, nominal_completed_epochs=85+epoch,
        source_checkpoint=provenance['checkpoint'], pilot_results=provenance['pilot_results'],
        optimizer_updates=updates, skipped_updates=skips, trainable_keys=[HEAD_WEIGHT],
        learning_rate=optimizer.param_groups[0]['lr'], objective=objective, pre_reference_grad=False,
        first_epoch_pilot_check=pilot_check,
        lr_schedule=dict(kind='cosine_by_epoch', start=1e-5, end=1e-6, epochs=40,
                         completed_epochs=epoch+1), **policy, **(matching_record or {}))


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--pilot-results', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--objective', choices=('final_boxes', 'final_matched_boxes'), default='final_boxes')
    args = parser.parse_args()
    dist_utils.setup_distributed(seed=0)
    output, failed, matching_capture = Path(args.output_dir), False, None
    matching_metadata = dict(FINAL_MATCHING_POLICY) if args.objective == 'final_matched_boxes' else {}
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Final-box-only long training requires exactly eight GPU processes')
        rank = dist_utils.get_rank()
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', rank)))
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            write_json(output/'status.json', dict(status='initializing', completed_epochs=0,
                objective=args.objective, **matching_metadata))
        torch.distributed.barrier()
        cfg, raw_model, provenance = build_model(args.config, args.checkpoint, pre_reference_grad=False)
        validate_training_protocol(cfg)
        pilot = load_pilot_results(args.pilot_results, provenance, objective=args.objective)
        data = cfg.yaml_cfg
        frozen_reference = snapshot_base(raw_model)
        source_weight = raw_model.state_dict()[HEAD_WEIGHT].detach().cpu().clone()
        if cfg.sync_bn:
            raw_model = nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)
        raw_model.to(device)
        criterion = cfg.criterion.to(device)
        guard_raw_losses(getattr(criterion, 'base_criterion', criterion))
        postprocessor = cfg.postprocessor.to(device)
        train_loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
        val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(train_loader) != 404 or len(train_loader.dataset) != 6471 or len(val_loader.dataset) != 548:
            raise ValueError('Expected 404 training attempts and the original 6471/548 image split')
        for loader, offset in ((train_loader, 0), (val_loader, 100000)):
            loader.generator = torch.Generator().manual_seed(offset+rank)
            if isinstance(loader.sampler, torch.utils.data.DistributedSampler):
                loader.sampler.seed = offset
        weight = dict(raw_model.named_parameters())[HEAD_WEIGHT]
        optimizer = torch.optim.AdamW([weight], lr=1e-5, weight_decay=1.25e-4, betas=(.9, .999))
        scaler = torch.cuda.amp.GradScaler(init_scale=256., growth_interval=10000)
        ema = SamplingHeadEMA(raw_model, decay=.99)
        model = dist_utils.warp_model(raw_model, find_unused_parameters=False)
        evaluator = cfg.evaluator
        provenance.update(source=str(ROOT), epochs=40, absolute_data_epochs=list(range(84,124)),
            seed=0, world_size=8, total_batch_size=16, validation_total_batch_size=32,
            learning_rate=1e-5, final_learning_rate=1e-6, lr_schedule='cosine_by_epoch_0_to_39',
            weight_decay=1.25e-4, clip_max_norm=.1, amp_init_scale=256., amp_growth_interval=10000,
            ema_decay=.99, ema_averaged_keys=[HEAD_WEIGHT], ema_updates_only_on_optimizer_step=True,
            primary_component='model', auxiliary_component='ema.module',
            all_other_parameters_frozen=True, bn_policy='eval', original_losses_unchanged=False,
            criterion_definitions_and_matching_unchanged=True, all_criterion_losses_computed=True,
            objective=args.objective, pre_reference_grad=False, augmentation_restarted=False,
            optimizer_resume=False, first_sampling_always_enabled=True,
            source_restore_policy='Temporarily restore source We; never disable first sampling',
            trainable_keys=[HEAD_WEIGHT], new_parameters=0, pilot_results=pilot['path'],
            pilot_protocol_validated=True, first_epoch_reproduction_required=True, **matching_metadata)
        if dist_utils.is_main_process():
            (output/'effective_config.yml').write_text(yaml.safe_dump(data, sort_keys=False))
            write_json(output/'provenance.json', provenance)

        def validate(module, epoch, restore_source=False):
            return evaluate_model(module, criterion, postprocessor, val_loader, evaluator,
                                  device, epoch, source_weight=source_weight if restore_source else None)

        initial_metrics = validate(raw_model, 83)
        initial_deviations = reference_deviations(initial_metrics, provenance['expected_metrics'])
        assert_base_unchanged(raw_model, frozen_reference)
        assert_base_unchanged(ema.module, frozen_reference)
        if dist_utils.is_main_process():
            write_json(output/'initial_validation.json', dict(passed=True, metrics=initial_metrics,
                metric_deviations=initial_deviations, metric_tolerance=METRIC_TOLERANCE,
                frozen_base_unchanged=True, source_epoch=83))
            write_json(output/'status.json', dict(status='training', completed_epochs=0,
                initial_validation_passed=True, optimizer_updates=0, skipped_updates=0,
                objective=args.objective, **matching_metadata))
        torch.distributed.barrier()
        dist_utils.setup_seed(0)
        updates = skips = 0
        best_raw = best_ema = float('-inf')
        best_raw_epoch = best_ema_epoch = None
        pilot_check = None
        started = time.monotonic()
        for epoch in range(40):
            learning_rate = epoch_learning_rate(epoch)
            for group in optimizer.param_groups:
                group['lr'] = learning_rate
            absolute_epoch = 84+epoch
            train_loader.set_epoch(absolute_epoch)
            train_loader.sampler.set_epoch(absolute_epoch)
            set_head_training_mode(model)
            criterion.train()
            if args.objective == 'final_matched_boxes':
                from tools.final_matching_supervision import FinalMatchingCapture
                matching_capture = FinalMatchingCapture(criterion)
            loss_sums, gradient_norms, matching_totals = {}, [], {}
            actual = skipped = nonfinite_gradient_attempts = 0
            before = weight.detach().clone()
            for step, (samples, targets) in enumerate(train_loader):
                samples = samples.to(device)
                targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                            for key, value in target.items()} for target in targets]
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast():
                    predictions = model(samples, targets=targets)
                with torch.cuda.amp.autocast(enabled=False):
                    inputs = criterion_inputs(predictions)
                    if matching_capture is not None:
                        matching_capture.begin()
                    losses = criterion(inputs, targets, epoch=absolute_epoch,
                                       step=step, global_step=epoch*404+step, epoch_step=404)
                    if matching_capture is not None:
                        losses.update(matching_capture.weighted_losses(inputs, targets))
                        for key, value in matching_capture.assignment_stats(targets).items():
                            matching_totals[key] = matching_totals.get(key, 0)+value
                    require_finite(losses, 'criterion_loss')
                    loss = training_objective(losses, args.objective)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                norm = float(torch.nn.utils.clip_grad_norm_([weight], .1))
                if math.isfinite(norm):
                    gradient_norms.append(norm)
                else:
                    nonfinite_gradient_attempts += 1
                stepped = step_optimizer(scaler, optimizer, ema, model)
                actual += int(stepped)
                skipped += int(not stepped)
                updates += int(stepped)
                skips += int(not stepped)
                reduced = dist_utils.reduce_dict(losses)
                for name, value in reduced.items():
                    loss_sums[name] = loss_sums.get(name, 0.)+float(value.detach())
                if dist_utils.is_main_process() and (step == 0 or (step+1)%100 == 0):
                    print(json.dumps(dict(epoch=epoch+1, data_epoch=absolute_epoch, step=step+1,
                        attempts_per_epoch=404, loss=float(loss.detach()), optimizer_updates=updates,
                        skipped_updates=skips, grad_norm=norm if math.isfinite(norm) else None,
                        amp_scale=scaler.get_scale(), pre_reference_grad=False,
                        objective=args.objective, learning_rate=learning_rate)), flush=True)
            counts = dist_utils.all_gather((actual, skipped, ema.updates))
            if any(item != (actual, skipped, updates) for item in counts) or actual+skipped != 404:
                raise RuntimeError('Head optimizer/EMA update accounting differs between ranks')
            matching_record = {}
            if matching_capture is not None:
                matching_capture.close()
                matching_capture = None
                rank_totals = dist_utils.all_gather(matching_totals)
                matching_record = dict(assignment_stats={key: sum(item[key] for item in rank_totals)
                    for key in matching_totals}, assignment_stats_scope='All ranks, current training epoch; supervision sets only')
            assert_base_unchanged(raw_model, frozen_reference)
            assert_base_unchanged(ema.module, frozen_reference)
            change = float((weight.detach()-before).abs().max())
            if actual == 0 or change == 0 or not math.isfinite(change):
                raise RuntimeError('The sampling projection did not receive finite parameter updates')
            raw_metrics = validate(raw_model, absolute_epoch)
            ema_metrics = validate(ema.module, absolute_epoch)
            source_metrics = validate(raw_model, absolute_epoch, restore_source=True)
            source_deviations = reference_deviations(source_metrics, provenance['expected_metrics'])
            assert_base_unchanged(raw_model, frozen_reference)
            assert_base_unchanged(ema.module, frozen_reference)
            if epoch == 0:
                pilot_check = validate_first_epoch(raw_metrics, ema_metrics, updates, skips, ema.updates, pilot)
                if dist_utils.is_main_process():
                    write_json(output/'first_epoch_pilot_check.json', pilot_check)
            raw_ap, ema_ap = metric_vector(raw_metrics)[0], metric_vector(ema_metrics)[0]
            improved_raw, improved_ema = raw_ap > best_raw, ema_ap > best_ema
            if improved_raw:
                best_raw, best_raw_epoch = raw_ap, epoch+1
            if improved_ema:
                best_ema, best_ema_epoch = ema_ap, epoch+1
            record = dict(epoch=epoch, completed_epochs=epoch+1, data_epoch=absolute_epoch, source_epoch=83,
                nominal_completed_epochs=85+epoch, pre_reference_grad=False, objective=args.objective,
                raw_metrics=raw_metrics, metrics=ema_metrics, source_restored_metrics=source_metrics,
                raw_minus_source_pp=[100*(a-b) for a,b in zip(metric_vector(raw_metrics),metric_vector(source_metrics))],
                ema_minus_source_pp=[100*(a-b) for a,b in zip(metric_vector(ema_metrics),metric_vector(source_metrics))],
                source_restored_matches_source=True, source_restored_metric_deviations=source_deviations,
                metric_tolerance=METRIC_TOLERANCE, frozen_base_unchanged=True, bn_buffers_unchanged=True,
                actual_updates=actual, skipped_updates=skipped, optimizer_updates=updates,
                total_skipped_updates=skips, ema_updates=ema.updates, learning_rate=learning_rate,
                head_max_abs_weight_change=change, head_weight_norm=float(weight.detach().float().norm()),
                finite_grad_norm_mean=sum(gradient_norms)/len(gradient_norms) if gradient_norms else None,
                nonfinite_gradient_attempts=nonfinite_gradient_attempts,
                train_objective_mean=training_objective(loss_sums, args.objective)/404,
                train={name:value/404 for name,value in loss_sums.items()},
                best_raw_ap=best_raw, best_ema_ap=best_ema,
                best_raw_epoch=best_raw_epoch, best_ema_epoch=best_ema_epoch,
                first_epoch_pilot_check=pilot_check, elapsed_seconds=time.monotonic()-started,
                **matching_metadata, **matching_record)
            if dist_utils.is_main_process():
                state = checkpoint_state(raw_model, ema, optimizer, scaler, epoch, raw_metrics,
                                         ema_metrics, provenance, updates, skips, pilot_check,
                                         matching_record=matching_record)
                torch.save(state, output/'last.pth')
                if args.objective == 'final_matched_boxes' and epoch == 5:
                    torch.save(state, output/'epoch6.pth')
                if improved_raw:
                    torch.save(state, output/'best_raw.pth')
                if improved_ema:
                    torch.save(state, output/'best_ema.pth')
                with (output/'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record, allow_nan=False)+'\n')
                write_json(output/'status.json', dict(record, status='completed' if epoch == 39 else 'training'))
    except BaseException as error:
        failed = True
        if dist_utils.is_main_process() and output.exists():
            path = output/'status.json'
            status = json.loads(path.read_text()) if path.exists() else {}
            status.update(status='failed', error=f'{type(error).__name__}: {error}')
            write_json(path, status)
        raise
    finally:
        if matching_capture is not None:
            matching_capture.close()
        if failed and dist_utils.is_dist_available_and_initialized():
            torch.distributed.destroy_process_group()
        elif not failed:
            dist_utils.cleanup()


if __name__ == '__main__':
    main()
