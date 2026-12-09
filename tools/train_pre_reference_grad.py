#!/usr/bin/env python3
"""One-epoch frozen-base sampling experiments with explicit gradient/objective choices."""
import argparse
from copy import deepcopy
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
from src.solver.det_engine import evaluate
from tools.evaluate_query_content_ablation import METRIC_TOLERANCE, metric_vector
from tools.train_boundary_query import criterion_inputs, guard_raw_losses, require_finite, write_json
from tools.train_query_content import set_training_mode
from tools.train_tangent_sampling import step_optimizer

HEAD_WEIGHT = 'first_sampling_head.projection.weight'
SOURCE_CHECKPOINT = Path('/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/'
                         'g5_sampling_v256_continue40_20261127_r1/sampling/results/best.pth')


def validate_pre_loss_scale(objective, pre_loss_scale):
    if not math.isfinite(pre_loss_scale) or pre_loss_scale < 0:
        raise ValueError('pre_loss_scale must be finite and nonnegative')
    if objective != 'final_pre_boxes' and pre_loss_scale != 1.:
        raise ValueError('Nondefault pre_loss_scale is supported only for final_pre_boxes')


def training_objective(losses, objective, pre_loss_scale=1.):
    """Select already-weighted criterion losses without changing its matching or outputs."""
    validate_pre_loss_scale(objective, pre_loss_scale)
    if objective == 'all':
        return sum(losses.values())
    if objective == 'final_boxes':
        return losses['loss_bbox'] + losses['loss_giou']
    if objective == 'final_matched_boxes':
        return losses['loss_bbox_final_match'] + losses['loss_giou_final_match']
    if objective == 'final_pre_boxes':
        if pre_loss_scale == 1.:
            # Preserve the legacy addition order exactly for the default experiment.
            return (losses['loss_bbox'] + losses['loss_giou']
                    + losses['loss_bbox_pre'] + losses['loss_giou_pre'])
        final = losses['loss_bbox'] + losses['loss_giou']
        if pre_loss_scale == 0.:
            return final
        return final + pre_loss_scale * (losses['loss_bbox_pre'] + losses['loss_giou_pre'])
    raise ValueError(f'Unknown training objective: {objective}')


def freeze_existing(model):
    trainable = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name == HEAD_WEIGHT)
        if parameter.requires_grad:
            trainable.append(name)
    if trainable != [HEAD_WEIGHT]:
        raise ValueError('Expected exactly the existing first sampling projection to train')


def load_initial_state(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if (not isinstance(checkpoint, dict)
            or checkpoint.get('epoch', checkpoint.get('last_epoch')) != 83
            or not isinstance(checkpoint.get('ema'), dict)
            or not isinstance(checkpoint['ema'].get('module'), dict)):
        raise ValueError('Expected the complete epoch83 / completed84 sampling EMA')
    expected, source = model.state_dict(), checkpoint['ema']['module']
    if set(source) != set(expected) or HEAD_WEIGHT not in source:
        raise ValueError('All sampling84 source tensor keys must match exactly')
    if expected[HEAD_WEIGHT].shape != (48, 384):
        raise ValueError('Expected the existing 18432-parameter sampling projection')
    if any(not isinstance(source[key], torch.Tensor) or source[key].shape != expected[key].shape
           or source[key].dtype != expected[key].dtype for key in source):
        raise ValueError('Source tensor shape or dtype differs from the sampling84 EMA')
    metrics = checkpoint.get('metrics', {})
    metric_vector(metrics)
    model.load_state_dict(source, strict=True)
    freeze_existing(model)
    return dict(checkpoint=str(Path(checkpoint_path).resolve()), checkpoint_component='ema.module',
                source_epoch=83, source_completed_epochs=84, expected_metrics=metrics,
                initialized_new_keys=[], original_tensors=len(source), strict_existing_tensors=True,
                trainable_parameters=18432, optimizer_restored=False, scaler_restored=False)


def build_model(config, checkpoint, pre_reference_grad=False):
    from src.core import YAMLConfig

    if Path(checkpoint).resolve() != SOURCE_CHECKPOINT.resolve():
        raise ValueError('Expected the unique sampling epoch83 EMA source checkpoint')
    cfg = YAMLConfig(str(config))
    data = cfg.yaml_cfg
    options, decoder = data['DFINEBoundaryScore'], data['DFINETransformer']
    if (data['model'] != 'DFINEBoundaryScore' or options.get('second_sampling', False)
            or options.get('first_sampling_query_conditioned', False)
            or options.get('first_weighting', False) or options.get('first_sampling_tangent_detail', False)
            or not options.get('first_sampling') or options.get('first_sampling_max_pixels', 2.) != 2.
            or not options.get('use_boundary_score') or options.get('query_pool_size') != 1200
            or options.get('use_query_content', False) or options.get('content_attention', False)
            or options.get('query_conditioned', False) or options.get('selection_penalty', 0) != 0
            or decoder['num_queries'] != 300 or decoder['num_layers'] != 6
            or decoder['num_points'] != [3, 6, 3]
            or data['DFINECriterion']['weight_dict']['loss_ddf'] != 0):
        raise ValueError('Expected unchanged C/G5 plus only the original first-layer sampler')
    data['HGNetv2']['pretrained'] = False
    decoder['pre_reference_grad'] = bool(pre_reference_grad)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = cfg.model
    provenance = load_initial_state(model, checkpoint)
    if (not model.first_sampling_enabled or model.second_sampling_enabled
            or model.first_weight_enabled or model.first_sampling_head.tangent_projection is not None
            or model.first_sampling_head.query_projection is not None
            or model.frontend.content_head is not None
            or model.decoder.pre_reference_grad != bool(pre_reference_grad)):
        raise ValueError('Expected only the original sampler and requested reference-gradient setting')
    provenance['pre_reference_grad'] = bool(pre_reference_grad)
    return cfg, model, provenance


def set_head_training_mode(model):
    """Retain native training aux/DN outputs while keeping all BN statistics fixed."""
    set_training_mode(model, True)


def snapshot_base(model):
    return {key: value.detach().cpu().clone()
            for key, value in dist_utils.de_parallel(model).state_dict().items() if key != HEAD_WEIGHT}


def assert_base_unchanged(model, reference):
    state = dist_utils.de_parallel(model).state_dict()
    if set(reference) != {key for key in state if key != HEAD_WEIGHT}:
        raise RuntimeError('Frozen detector state keys changed')
    for key, value in reference.items():
        if not torch.equal(state[key].detach().cpu(), value):
            raise RuntimeError(f'Frozen detector state changed: {key}')
    return True


class SamplingHeadEMA:
    """Average only the existing sampler; every other tensor stays identical."""
    def __init__(self, model, decay=.99):
        self.module = deepcopy(dist_utils.de_parallel(model)).eval().requires_grad_(False)
        self.decay, self.updates = decay, 0

    @torch.no_grad()
    def update(self, model):
        source = dist_utils.de_parallel(model).state_dict()[HEAD_WEIGHT]
        self.module.state_dict()[HEAD_WEIGHT].mul_(self.decay).add_(source, alpha=1-self.decay)
        self.updates += 1

    def state_dict(self):
        return dict(module=self.module.state_dict(), updates=self.updates, decay=self.decay,
                    averaged_keys=[HEAD_WEIGHT])


def evaluate_model(model, criterion, postprocessor, loader, evaluator, device, epoch,
                   source_weight=None):
    """Optionally restore source We during evaluation, keeping first sampling enabled."""
    parameters = list(model.parameters())
    flags = [parameter.requires_grad for parameter in parameters]
    weight = dist_utils.de_parallel(model).state_dict()[HEAD_WEIGHT]
    trained_weight = weight.clone() if source_weight is not None else None
    try:
        model.requires_grad_(False)
        if source_weight is not None:
            weight.copy_(source_weight.to(weight))
        metrics, _ = evaluate(model, criterion, postprocessor, loader, evaluator, device,
                              epoch=epoch, use_wandb=False)
        metric_vector(metrics)
        return metrics
    finally:
        if trained_weight is not None:
            weight.copy_(trained_weight)
        for parameter, flag in zip(parameters, flags):
            parameter.requires_grad_(flag)


def reference_deviations(actual, expected):
    values = [abs(a-b) for a,b in zip(metric_vector(actual), metric_vector(expected))]
    if not all(dist_utils.all_gather(max(values) <= METRIC_TOLERANCE)):
        raise RuntimeError('Source-weight inference did not reproduce all twelve source metrics')
    return values


def validate_training_protocol(cfg):
    data = cfg.yaml_cfg
    if (cfg.epochs != 1 or data['train_dataloader']['total_batch_size'] != 16
            or data['val_dataloader']['total_batch_size'] != 32
            or data['train_dataloader']['collate_fn']['stop_epoch'] != 72
            or data['train_dataloader']['dataset']['transforms']['policy']['epoch'] != 72):
        raise ValueError('Expected one epoch, train/val batches16/32 and unchanged stage2 augmentation')


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--pre-reference-grad', type=int, choices=(0, 1), required=True)
    parser.add_argument('--objective', choices=('all', 'final_boxes', 'final_pre_boxes',
                                               'final_matched_boxes'), default='all')
    parser.add_argument('--pre-loss-scale', type=float, default=1.)
    args = parser.parse_args()
    validate_pre_loss_scale(args.objective, args.pre_loss_scale)
    if args.objective in ('final_pre_boxes', 'final_matched_boxes') and args.pre_reference_grad:
        raise ValueError('This objective must retain the original detached initial reference')
    dist_utils.setup_distributed(seed=0)
    output, failed, matching_capture = Path(args.output_dir), False, None
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('The paired sampling experiment requires exactly eight GPU processes')
        rank = dist_utils.get_rank()
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', rank)))
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            write_json(output/'status.json', dict(status='initializing', completed_epochs=0,
                objective=args.objective, pre_loss_scale=args.pre_loss_scale))
        torch.distributed.barrier()
        cfg, raw_model, provenance = build_model(args.config, args.checkpoint,
                                                pre_reference_grad=bool(args.pre_reference_grad))
        validate_training_protocol(cfg)
        data = cfg.yaml_cfg
        frozen_reference = snapshot_base(raw_model)
        source_weight = raw_model.state_dict()[HEAD_WEIGHT].detach().cpu().clone()
        if cfg.sync_bn:
            raw_model = nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)
        raw_model.to(device)
        criterion = cfg.criterion.to(device)
        pre_coefficient = (args.pre_loss_scale if args.objective == 'final_pre_boxes'
                           else float(args.objective == 'all'))
        effective_pre_weights = {key+'_pre': pre_coefficient*criterion.weight_dict[key]
                                 for key in ('loss_bbox', 'loss_giou')}
        guard_raw_losses(getattr(criterion, 'base_criterion', criterion))
        matching_metadata = {}
        if args.objective == 'final_matched_boxes':
            from tools.final_matching_supervision import FinalMatchingCapture
            matching_capture = FinalMatchingCapture(criterion)
            matching_metadata = dict(backward_matching='Native final-layer one-to-one pairs',
                backward_normalization='Original decoder union query-count mean across ranks',
                native_criterion_unmodified=True)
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
        provenance.update(source=str(ROOT), epochs=1, absolute_data_epochs=[84], seed=0, world_size=8,
            total_batch_size=16, validation_total_batch_size=32, learning_rate=1e-5,
            lr_schedule='constant_one_epoch', weight_decay=1.25e-4, clip_max_norm=.1,
            amp_init_scale=256., amp_growth_interval=10000, ema_decay=.99,
            ema_averaged_keys=[HEAD_WEIGHT], ema_updates_only_on_optimizer_step=True,
            primary_component='model', auxiliary_component='ema.module',
            all_other_parameters_frozen=True, bn_policy='eval',
            original_losses_unchanged=args.objective == 'all',
            criterion_definitions_and_matching_unchanged=True, all_criterion_losses_computed=True,
            objective=args.objective,
            pre_loss_scale=args.pre_loss_scale, effective_pre_loss_coefficient=pre_coefficient,
            effective_pre_loss_weights=effective_pre_weights,
            augmentation_restarted=False, optimizer_resume=False, first_sampling_always_enabled=True,
            source_restore_policy='Temporarily restore source first_sampling_head.projection.weight; never disable sampling',
            trainable_keys=[HEAD_WEIGHT], new_parameters=0)
        provenance.update(matching_metadata)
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
                objective=args.objective, pre_loss_scale=args.pre_loss_scale,
                effective_pre_loss_coefficient=pre_coefficient,
                effective_pre_loss_weights=effective_pre_weights, **matching_metadata))
        torch.distributed.barrier()
        dist_utils.setup_seed(0)
        absolute_epoch = 84
        train_loader.set_epoch(absolute_epoch)
        train_loader.sampler.set_epoch(absolute_epoch)
        set_head_training_mode(model)
        criterion.train()
        loss_sums, gradient_norms, matching_totals = {}, [], {}
        updates = skips = nonfinite_gradient_attempts = 0
        before = weight.detach().clone()
        started = time.monotonic()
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
                                   step=step, global_step=step, epoch_step=404)
                if matching_capture is not None:
                    losses.update(matching_capture.weighted_losses(inputs, targets))
                    for key, value in matching_capture.assignment_stats(targets).items():
                        matching_totals[key] = matching_totals.get(key, 0)+value
                require_finite(losses, 'criterion_loss')
                loss = training_objective(losses, args.objective, pre_loss_scale=args.pre_loss_scale)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = float(torch.nn.utils.clip_grad_norm_([weight], .1))
            if math.isfinite(norm):
                gradient_norms.append(norm)
            else:
                nonfinite_gradient_attempts += 1
            stepped = step_optimizer(scaler, optimizer, ema, model)
            updates += int(stepped)
            skips += int(not stepped)
            reduced = dist_utils.reduce_dict(losses)
            for name, value in reduced.items():
                loss_sums[name] = loss_sums.get(name, 0.)+float(value.detach())
            if dist_utils.is_main_process() and (step == 0 or (step+1)%100 == 0):
                print(json.dumps(dict(epoch=1, data_epoch=absolute_epoch, step=step+1,
                    attempts_per_epoch=404, loss=float(loss.detach()), optimizer_updates=updates,
                    skipped_updates=skips, grad_norm=norm if math.isfinite(norm) else None,
                    amp_scale=scaler.get_scale(), pre_reference_grad=bool(args.pre_reference_grad),
                    objective=args.objective, pre_loss_scale=args.pre_loss_scale)), flush=True)
        counts = dist_utils.all_gather((updates, skips, ema.updates))
        if any(item != (updates, skips, updates) for item in counts) or updates+skips != 404:
            raise RuntimeError('Head optimizer/EMA update accounting differs between ranks')
        matching_record = {}
        if matching_capture is not None:
            matching_capture.close()
            rank_totals = dist_utils.all_gather(matching_totals)
            matching_record = dict(assignment_stats={key: sum(item[key] for item in rank_totals)
                for key in matching_totals}, assignment_stats_scope='All ranks, full training epoch; supervision sets only')
        assert_base_unchanged(raw_model, frozen_reference)
        assert_base_unchanged(ema.module, frozen_reference)
        change = float((weight.detach()-before).abs().max())
        if updates == 0 or change == 0 or not math.isfinite(change):
            raise RuntimeError('The sampling projection did not receive finite parameter updates')
        raw_metrics = validate(raw_model, absolute_epoch)
        ema_metrics = validate(ema.module, absolute_epoch)
        source_metrics = validate(raw_model, absolute_epoch, restore_source=True)
        source_deviations = reference_deviations(source_metrics, provenance['expected_metrics'])
        assert_base_unchanged(raw_model, frozen_reference)
        assert_base_unchanged(ema.module, frozen_reference)
        record = dict(epoch=0, completed_epochs=1, data_epoch=84, source_epoch=83,
            nominal_completed_epochs=85, pre_reference_grad=bool(args.pre_reference_grad),
            objective=args.objective,
            pre_loss_scale=args.pre_loss_scale, effective_pre_loss_coefficient=pre_coefficient,
            effective_pre_loss_weights=effective_pre_weights,
            raw_metrics=raw_metrics, metrics=ema_metrics, source_restored_metrics=source_metrics,
            raw_minus_source_pp=[100*(a-b) for a,b in zip(metric_vector(raw_metrics),metric_vector(source_metrics))],
            ema_minus_source_pp=[100*(a-b) for a,b in zip(metric_vector(ema_metrics),metric_vector(source_metrics))],
            source_restored_matches_source=True, source_restored_metric_deviations=source_deviations,
            metric_tolerance=METRIC_TOLERANCE, frozen_base_unchanged=True, bn_buffers_unchanged=True,
            actual_updates=updates, skipped_updates=skips, optimizer_updates=updates,
            ema_updates=ema.updates, learning_rate=1e-5, head_max_abs_weight_change=change,
            head_weight_norm=float(weight.detach().float().norm()),
            finite_grad_norm_mean=sum(gradient_norms)/len(gradient_norms) if gradient_norms else None,
            nonfinite_gradient_attempts=nonfinite_gradient_attempts,
            train_objective_mean=training_objective(loss_sums, args.objective, args.pre_loss_scale)/404,
            train={name:value/404 for name,value in loss_sums.items()},
            elapsed_seconds=time.monotonic()-started, **matching_metadata, **matching_record)
        if dist_utils.is_main_process():
            state = dict(checkpoint_role='pre_reference_gradient_sampling_frozen_base_training',
                model=raw_model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                scaler=scaler.state_dict(), metrics=ema_metrics, raw_metrics=raw_metrics,
                epoch=0, completed_epochs=1, source_epoch=83, source_completed_epochs=84,
                nominal_completed_epochs=85, source_checkpoint=provenance['checkpoint'],
                optimizer_updates=updates, skipped_updates=skips, trainable_keys=[HEAD_WEIGHT],
                learning_rate=1e-5, pre_reference_grad=bool(args.pre_reference_grad),
                objective=args.objective, pre_loss_scale=args.pre_loss_scale,
                effective_pre_loss_coefficient=pre_coefficient,
                effective_pre_loss_weights=effective_pre_weights, **matching_metadata, **matching_record)
            torch.save(state, output/'last.pth')
            (output/'metrics.jsonl').write_text(json.dumps(record, allow_nan=False)+'\n')
            write_json(output/'status.json', dict(record, status='completed'))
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
