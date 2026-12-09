#!/usr/bin/env python3
"""One-epoch sampler/first-G5-query-gate adaptation with the original final-box loss."""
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
from tools.train_pre_reference_grad import (
    HEAD_WEIGHT, build_model, reference_deviations, set_head_training_mode,
    training_objective, validate_training_protocol)
from tools.train_tangent_sampling import step_optimizer

GATE_KEYS = ('refiner.heads.0.query_projection.weight',
             'refiner.heads.0.query_projection.bias')


def configure_trainable(model, mode):
    """Select existing parameters without changing their initialized values."""
    choices = {'sampler_only': (HEAD_WEIGHT,), 'gate_only': GATE_KEYS,
               'joint': (HEAD_WEIGHT, *GATE_KEYS)}
    if mode not in choices:
        raise ValueError(f'Unknown adaptation mode: {mode}')
    module = dist_utils.de_parallel(model)
    parameters = dict(module.named_parameters())
    shapes = {HEAD_WEIGHT: (48, 384), GATE_KEYS[0]: (64, 256), GATE_KEYS[1]: (64,)}
    if any(key not in parameters or tuple(parameters[key].shape) != shape
           for key, shape in shapes.items()):
        raise ValueError('Expected the original 18432-parameter sampler and 16448-parameter G5 gate')
    if len(module.refiner.heads) != 6 or module.refiner.heads[0].query_fusion != 'channel_gate':
        raise ValueError('Expected six original G5 heads with first-layer channel gating')
    keys = choices[mode]
    for key, parameter in parameters.items():
        parameter.requires_grad_(key in keys)
        parameter.grad = None
    return {key: parameters[key] for key in keys}


def snapshot_frozen(model, keys):
    return {key: value.detach().cpu().clone()
            for key, value in dist_utils.de_parallel(model).state_dict().items() if key not in keys}


def assert_frozen_unchanged(model, reference, keys):
    state = dist_utils.de_parallel(model).state_dict()
    if set(reference) != set(state).difference(keys):
        raise RuntimeError('Frozen detector state keys changed')
    for key, value in reference.items():
        if not torch.equal(state[key].detach().cpu(), value):
            raise RuntimeError(f'Frozen detector state changed: {key}')
    return True


class TrainableEMA:
    """Average exactly the trainable tensors; preserve all frozen tensors and buffers."""
    def __init__(self, model, keys, decay=.99):
        self.keys = tuple(keys)
        self.module = deepcopy(dist_utils.de_parallel(model)).eval().requires_grad_(False)
        self.decay, self.updates = decay, 0

    @torch.no_grad()
    def update(self, model):
        source, target = dist_utils.de_parallel(model).state_dict(), self.module.state_dict()
        for key in self.keys:
            target[key].mul_(self.decay).add_(source[key], alpha=1-self.decay)
        self.updates += 1

    def state_dict(self):
        return dict(module=self.module.state_dict(), updates=self.updates, decay=self.decay,
                    averaged_keys=list(self.keys))


def evaluate_model(model, criterion, postprocessor, loader, evaluator, device, epoch,
                   source_state=None):
    """Optionally restore every selected source tensor, then restore the trained state."""
    parameters = list(model.parameters())
    flags = [parameter.requires_grad for parameter in parameters]
    state = dist_utils.de_parallel(model).state_dict()
    trained = {key: state[key].clone() for key in source_state} if source_state is not None else {}
    try:
        model.requires_grad_(False)
        with torch.no_grad():
            for key, source in (source_state or {}).items():
                state[key].copy_(source.to(state[key]))
        metrics, _ = evaluate(model, criterion, postprocessor, loader, evaluator, device,
                              epoch=epoch, use_wandb=False)
        metric_vector(metrics)
        return metrics
    finally:
        with torch.no_grad():
            for key, value in trained.items():
                state[key].copy_(value)
        for parameter, flag in zip(parameters, flags):
            parameter.requires_grad_(flag)


def gradient_group_norms(selected):
    groups = {'sampler': [], 'gate': []}
    for key, parameter in selected.items():
        if parameter.grad is None:
            raise RuntimeError(f'Missing selected-parameter gradient: {key}')
        groups['sampler' if key == HEAD_WEIGHT else 'gate'].append(parameter.grad.detach().float().norm())
    return {name: float(torch.stack(values).norm()) if values else 0.
            for name, values in groups.items()}


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--mode', choices=('joint', 'gate_only'), default='joint')
    args = parser.parse_args()
    dist_utils.setup_distributed(seed=0)
    output, failed = Path(args.output_dir), False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('The limited joint experiment requires exactly eight GPU processes')
        rank = dist_utils.get_rank()
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', rank)))
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            write_json(output/'status.json', dict(status='initializing', completed_epochs=0,
                                                 mode=args.mode, objective='final_boxes'))
        torch.distributed.barrier()
        cfg, raw_model, provenance = build_model(args.config, args.checkpoint, pre_reference_grad=False)
        validate_training_protocol(cfg)
        data = cfg.yaml_cfg
        selected = configure_trainable(raw_model, args.mode)
        keys = tuple(selected)
        frozen_reference = snapshot_frozen(raw_model, keys)
        source_state = {key: value.detach().cpu().clone() for key, value in selected.items()}
        if cfg.sync_bn:
            raw_model = nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)
        raw_model.to(device)
        selected = configure_trainable(raw_model, args.mode)
        trainable_parameters = sum(parameter.numel() for parameter in selected.values())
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
        optimizer = torch.optim.AdamW(list(selected.values()), lr=1e-5, weight_decay=1.25e-4,
                                     betas=(.9, .999))
        scaler = torch.cuda.amp.GradScaler(init_scale=256., growth_interval=10000)
        ema = TrainableEMA(raw_model, keys, decay=.99)
        model = dist_utils.warp_model(raw_model, find_unused_parameters=False)
        evaluator = cfg.evaluator
        provenance.update(source=str(ROOT), mode=args.mode, epochs=1, absolute_data_epochs=[84], seed=0,
            world_size=8, total_batch_size=16, validation_total_batch_size=32, learning_rate=1e-5,
            lr_schedule='constant_one_epoch', weight_decay=1.25e-4, clip_max_norm=.1,
            clip_policy='Global norm over all selected sampler/gate parameters',
            amp_init_scale=256., amp_growth_interval=10000, ema_decay=.99,
            ema_averaged_keys=list(keys), ema_updates_only_on_optimizer_step=True,
            primary_component='model', auxiliary_component='ema.module',
            all_other_parameters_frozen=True, bn_policy='eval', original_losses_unchanged=False,
            criterion_definitions_and_matching_unchanged=True, all_criterion_losses_computed=True,
            objective='final_boxes', pre_reference_grad=False, effective_pre_loss_coefficient=0.,
            augmentation_restarted=False, optimizer_resume=False, first_sampling_always_enabled=True,
            source_restore_policy='Temporarily restore all named trainable tensors; keep sampler/G5 enabled',
            trainable_keys=list(keys), trainable_parameters=trainable_parameters, new_parameters=0,
            gate_layer_index=0, gate_initialization='Original source84 EMA; no reset')
        if dist_utils.is_main_process():
            (output/'effective_config.yml').write_text(yaml.safe_dump(data, sort_keys=False))
            write_json(output/'provenance.json', provenance)

        def validate(module, epoch, restore_source=False):
            return evaluate_model(module, criterion, postprocessor, val_loader, evaluator,
                                  device, epoch, source_state=source_state if restore_source else None)

        initial_metrics = validate(raw_model, 83)
        initial_deviations = reference_deviations(initial_metrics, provenance['expected_metrics'])
        assert_frozen_unchanged(raw_model, frozen_reference, keys)
        assert_frozen_unchanged(ema.module, frozen_reference, keys)
        if dist_utils.is_main_process():
            write_json(output/'initial_validation.json', dict(passed=True, metrics=initial_metrics,
                metric_deviations=initial_deviations, metric_tolerance=METRIC_TOLERANCE,
                frozen_base_unchanged=True, source_epoch=83))
            write_json(output/'status.json', dict(status='training', completed_epochs=0,
                initial_validation_passed=True, optimizer_updates=0, skipped_updates=0,
                mode=args.mode, objective='final_boxes', trainable_keys=list(keys)))
        torch.distributed.barrier()
        dist_utils.setup_seed(0)
        absolute_epoch = 84
        train_loader.set_epoch(absolute_epoch)
        train_loader.sampler.set_epoch(absolute_epoch)
        set_head_training_mode(model)
        criterion.train()
        loss_sums, gradient_norms = {}, []
        group_norms = {'sampler': [], 'gate': []}
        updates = skips = nonfinite_gradient_attempts = clipped_attempts = 0
        started = time.monotonic()
        for step, (samples, targets) in enumerate(train_loader):
            samples = samples.to(device)
            targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                        for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                predictions = model(samples, targets=targets)
            with torch.cuda.amp.autocast(enabled=False):
                losses = criterion(criterion_inputs(predictions), targets, epoch=absolute_epoch,
                                   step=step, global_step=step, epoch_step=404)
                require_finite(losses, 'criterion_loss')
                loss = training_objective(losses, 'final_boxes')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            current_groups = gradient_group_norms(selected)
            norm = float(torch.nn.utils.clip_grad_norm_(list(selected.values()), .1))
            if math.isfinite(norm):
                gradient_norms.append(norm)
                clipped_attempts += int(norm > .1)
                for name, value in current_groups.items():
                    group_norms[name].append(value)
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
                    group_gradient_norms={k: v if math.isfinite(v) else None for k,v in current_groups.items()},
                    gradient_was_clipped=math.isfinite(norm) and norm > .1,
                    amp_scale=scaler.get_scale(), pre_reference_grad=False,
                    objective='final_boxes', mode=args.mode)), flush=True)
        counts = dist_utils.all_gather((updates, skips, ema.updates))
        if any(item != (updates, skips, updates) for item in counts) or updates+skips != 404:
            raise RuntimeError('Selected optimizer/EMA update accounting differs between ranks')
        assert_frozen_unchanged(raw_model, frozen_reference, keys)
        assert_frozen_unchanged(ema.module, frozen_reference, keys)
        changes = {key: float((value.detach().cpu()-source_state[key]).abs().max())
                   for key, value in selected.items()}
        if updates == 0 or any(value <= 0 or not math.isfinite(value) for value in changes.values()):
            raise RuntimeError('A selected sampler/gate tensor did not receive finite updates')
        raw_metrics = validate(raw_model, absolute_epoch)
        ema_metrics = validate(ema.module, absolute_epoch)
        source_metrics = validate(raw_model, absolute_epoch, restore_source=True)
        source_deviations = reference_deviations(source_metrics, provenance['expected_metrics'])
        assert_frozen_unchanged(raw_model, frozen_reference, keys)
        assert_frozen_unchanged(ema.module, frozen_reference, keys)
        record = dict(epoch=0, completed_epochs=1, data_epoch=84, source_epoch=83,
            nominal_completed_epochs=85, mode=args.mode, pre_reference_grad=False, objective='final_boxes',
            trainable_keys=list(keys), trainable_parameters=trainable_parameters,
            raw_metrics=raw_metrics, metrics=ema_metrics, source_restored_metrics=source_metrics,
            raw_minus_source_pp=[100*(a-b) for a,b in zip(metric_vector(raw_metrics),metric_vector(source_metrics))],
            ema_minus_source_pp=[100*(a-b) for a,b in zip(metric_vector(ema_metrics),metric_vector(source_metrics))],
            source_restored_matches_source=True, source_restored_metric_deviations=source_deviations,
            metric_tolerance=METRIC_TOLERANCE, frozen_base_unchanged=True, bn_buffers_unchanged=True,
            actual_updates=updates, skipped_updates=skips, optimizer_updates=updates,
            ema_updates=ema.updates, learning_rate=1e-5, parameter_max_abs_changes=changes,
            parameter_norms={key: float(value.detach().float().norm()) for key,value in selected.items()},
            finite_grad_norm_mean=sum(gradient_norms)/len(gradient_norms) if gradient_norms else None,
            finite_group_gradient_norm_means={key: sum(values)/len(values) if values else None
                                              for key,values in group_norms.items()},
            gradient_clipped_attempts=clipped_attempts, nonfinite_gradient_attempts=nonfinite_gradient_attempts,
            train_objective_mean=training_objective(loss_sums, 'final_boxes')/404,
            train={name:value/404 for name,value in loss_sums.items()},
            elapsed_seconds=time.monotonic()-started)
        if dist_utils.is_main_process():
            state = dict(checkpoint_role='sampling_first_g5_gate_limited_adaptation',
                model=raw_model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                scaler=scaler.state_dict(), metrics=ema_metrics, raw_metrics=raw_metrics,
                epoch=0, completed_epochs=1, source_epoch=83, source_completed_epochs=84,
                nominal_completed_epochs=85, source_checkpoint=provenance['checkpoint'],
                optimizer_updates=updates, skipped_updates=skips, trainable_keys=list(keys),
                trainable_parameters=trainable_parameters, mode=args.mode,
                learning_rate=1e-5, pre_reference_grad=False, objective='final_boxes')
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
        if failed and dist_utils.is_dist_available_and_initialized():
            torch.distributed.destroy_process_group()
        elif not failed:
            dist_utils.cleanup()


if __name__ == '__main__':
    main()
