#!/usr/bin/env python3
"""Compare sampler, first G5 gate and joint final-box updates on eight real batches."""
import argparse
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.preflight_boundary_score import require
from tools.probe_pre_reference_grad import snapshot, assert_same, rng_state, restore_rng
from tools.probe_final_sampling_objective import fixed_pair_iou, iou_group_summary
from tools.probe_query_condition_sampling import ConditionObserver
from tools.probe_query_attention import scaled_localization_gradients
from tools.train_boundary_query import criterion_inputs, guard_raw_losses, require_finite
from tools.train_pre_reference_grad import training_objective

MODES = ('sampler_only', 'gate_only', 'joint')


def summarize_gradients(gradients, sampler_key, gate_keys):
    norms = {}
    for name, gradient in gradients.items():
        require(gradient is not None and torch.isfinite(gradient).all()
                and gradient.norm() > 0, f'Missing finite nonzero final gradient: {name}')
        norms[name] = float(gradient.float().norm())
    return dict(parameter_gradient_norms=norms,
                sampler_gradient_norm=norms.get(sampler_key, 0.),
                gate_gradient_norm=math.sqrt(sum(norms.get(k, 0.)**2 for k in gate_keys)),
                total_gradient_norm=math.sqrt(sum(value**2 for value in norms.values())))


def compare_gradients(reference, actual):
    require(reference.shape == actual.shape and torch.isfinite(reference).all()
            and torch.isfinite(actual).all(), 'Invalid source gradient comparison')
    difference = (actual - reference).float()
    relative = float(difference.norm() / reference.float().norm().clamp_min(1e-12))
    maximum = float(difference.abs().max())
    require(relative <= 1e-4 and maximum <= 1e-6,
            f'Joint sampler gradient differs at the same source weights: {relative=}, {maximum=}')
    return dict(passed=True, relative_l2_difference=relative, max_abs_difference=maximum,
                relative_l2_tolerance=1e-4, max_abs_tolerance=1e-6)


def assert_inactive_gradients_absent(model, active_keys):
    for name, parameter in model.named_parameters():
        if name not in active_keys:
            require(parameter.grad is None, f'Frozen parameter received gradient: {name}')


def run(args, report):
    from src.misc import dist_utils
    from tools.train_pre_reference_grad import build_model, set_head_training_mode, HEAD_WEIGHT
    from tools.train_sampling_g5_gate import (
        GATE_KEYS, configure_trainable, snapshot_frozen, assert_frozen_unchanged)

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    dist_utils.setup_seed(0)
    torch.backends.cudnn.benchmark = False
    cfg, model, provenance = build_model(args.config, args.checkpoint, pre_reference_grad=False)
    cfg.yaml_cfg['train_dataloader'].update(total_batch_size=2, num_workers=0, shuffle=False)
    loader = cfg.train_dataloader
    loader.set_epoch(84)
    model.cuda()
    set_head_training_mode(model)
    joint_parameters = configure_trainable(model, 'joint')
    all_keys = tuple(joint_parameters)
    source_state = {name: parameter.detach().clone() for name, parameter in joint_parameters.items()}
    frozen = snapshot_frozen(model, all_keys)
    require(not model.decoder.pre_reference_grad, 'Initial reference must retain the original detach')
    criterion = cfg.criterion.cuda().train()
    guard_raw_losses(criterion)
    original_boxes = criterion.loss_boxes
    box_calls, matches = [], []

    def capture_boxes(outputs, targets, indices, num_boxes, **kwargs):
        if not box_calls:
            box_calls.append((indices, num_boxes, kwargs))
        return original_boxes(outputs, targets, indices, num_boxes, **kwargs)

    def restore_source():
        with torch.no_grad():
            for name, parameter in joint_parameters.items():
                parameter.copy_(source_state[name])

    criterion.loss_boxes = capture_boxes
    handle = criterion.matcher.register_forward_hook(lambda m, i, o: matches.append(snapshot(o)))
    provenance = dict(provenance)
    provenance['initial_loader_trainable_parameters'] = provenance.pop('trainable_parameters')
    report.update(checkpoint_load=provenance, steps=[], transient_state_discarded=True,
        trainable_keys_by_mode={mode: list(configure_trainable(model, mode)) for mode in MODES},
        joint_trainable_parameters=sum(p.numel() for p in joint_parameters.values()),
        lr=1e-5, weight_decay=1.25e-4, clip_max_norm=.1, objective='final_boxes',
        pre_reference_grad=False, complete_criterion_and_matching_unchanged=True,
        fixed_pair_policy='Original final-loss union indices, original normalizer and loss weights',
        grouping='Source final box IoU of fixed ordinary union query/GT pairs; GT may repeat',
        improved_iou_epsilon=1e-6, geometry_is_training_batch_diagnostic_not_validation=True)
    aggregate = {mode: dict(source=[], updated=[], losses=[]) for mode in MODES}
    try:
        for step, (samples, targets) in enumerate(loader):
            if step == 8:
                break
            samples = samples.cuda()
            targets = [{k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in t.items()}
                       for t in targets]
            require(tuple(samples.shape) == (2, 3, 640, 640), 'Expected stage2 batch2/640')
            state = rng_state()
            values_reference, sampler_gradient_reference, records = None, None, []
            gradient_comparison = None
            for mode in MODES:
                restore_source()
                parameters = configure_trainable(model, mode)
                model.zero_grad(set_to_none=True)
                observer = ConditionObserver()
                model.first_sampling_observer = observer
                optimizer = torch.optim.AdamW(list(parameters.values()), lr=1e-5, weight_decay=1.25e-4)
                scaler = torch.cuda.amp.GradScaler(init_scale=256., growth_interval=10000)
                restore_rng(state)
                box_calls.clear(); matches.clear()
                with torch.cuda.amp.autocast():
                    outputs = model(samples, targets=targets)
                with torch.cuda.amp.autocast(enabled=False):
                    losses = criterion(criterion_inputs(outputs), targets, epoch=84,
                                       step=step, global_step=step, epoch_step=404)
                require_finite(losses)
                require(observer.events['pre_boxes']['num_denoising'] > 0, 'Probe requires native DN')
                for item in [outputs, *outputs['aux_outputs'], *outputs['dn_outputs']]:
                    require(not item['ref_points'].requires_grad, 'FGL references must stay detached')
                inputs = observer.events['sampling_input']
                require(not inputs['evidence'].requires_grad and not inputs['content'].requires_grad
                        and not inputs['boxes_unact'].requires_grad, 'C inputs must stay frozen/detached')
                values = snapshot(dict(outputs=outputs, losses=losses, matches=matches,
                                       events=observer.events, layers=observer.layers))
                if values_reference is None:
                    values_reference = values
                else:
                    assert_same(values_reference, values, 'same_weight_forward_loss_matching')
                final_loss = training_objective(losses, 'final_boxes')
                gradients, _ = scaled_localization_gradients(final_loss, parameters, scaler)
                summary = summarize_gradients(gradients, HEAD_WEIGHT, GATE_KEYS)
                if mode == 'sampler_only':
                    sampler_gradient_reference = gradients[HEAD_WEIGHT].cpu().clone()
                elif mode == 'joint':
                    gradient_comparison = compare_gradients(
                        sampler_gradient_reference, gradients[HEAD_WEIGHT].cpu())
                indices, normalizer, metadata = box_calls[0]
                source_iou = fixed_pair_iou(outputs['pred_boxes'], targets, indices).cpu()
                fixed_before = float(final_loss.detach())
                scaler.scale(final_loss).backward()
                scaler.unscale_(optimizer)
                actual = summarize_gradients({name: p.grad for name, p in parameters.items()},
                                             HEAD_WEIGHT, GATE_KEYS)
                assert_inactive_gradients_absent(model, parameters)
                norm = float(torch.nn.utils.clip_grad_norm_(list(parameters.values()), .1))
                require(math.isfinite(norm) and norm > 0, 'Invalid joint objective gradient')
                calls = []
                update_handle = optimizer.register_step_post_hook(lambda *a: calls.append(True))
                try:
                    scaler.step(optimizer); scaler.update()
                finally:
                    update_handle.remove()
                require(len(calls) == 1, 'AMP skipped diagnostic update')
                changes = {name: float((p.detach() - source_state[name]).abs().max())
                           for name, p in joint_parameters.items()}
                for name, change in changes.items():
                    if name in parameters:
                        require(math.isfinite(change) and change > 0, f'No finite update: {name}')
                    else:
                        require(change == 0, f'Frozen candidate parameter changed: {name}')
                record = dict(mode=mode, trainable_keys=list(parameters),
                    trainable_parameters=sum(p.numel() for p in parameters.values()),
                    scaled_autograd_gradients=summary, backward_gradients=actual,
                    objective_gradient_norm=norm, gradient_was_clipped=norm > .1,
                    parameter_max_abs_changes=changes, fixed_final_loss_before=fixed_before,
                    original_union_normalizer=normalizer, inactive_gradients_absent=True,
                    optimizer_update_executed=True)
                model.first_sampling_observer = None
                observer.clear()
                del outputs, losses, final_loss, gradients, item, inputs
                restore_rng(state)
                with torch.no_grad(), torch.cuda.amp.autocast():
                    updated = model(samples, targets=targets)
                with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
                    fixed_losses = original_boxes(criterion_inputs(updated), targets, indices,
                                                  normalizer, **metadata)
                    fixed_after = sum(fixed_losses[k] * criterion.weight_dict[k]
                                      for k in ('loss_bbox', 'loss_giou'))
                    updated_iou = fixed_pair_iou(updated['pred_boxes'], targets, indices).cpu()
                change = float(fixed_after) - fixed_before
                record.update(fixed_final_loss_after=float(fixed_after), fixed_final_loss_change=change,
                              final_iou_groups=iou_group_summary(source_iou, updated_iou))
                aggregate[mode]['source'].append(source_iou)
                aggregate[mode]['updated'].append(updated_iou)
                aggregate[mode]['losses'].append(change)
                records.append(record)
                assert_frozen_unchanged(model, frozen, all_keys)
                del updated, fixed_losses, fixed_after
            entry = dict(batch=step, forward_loss_matching_exact=True,
                         joint_vs_sampler_gradient=gradient_comparison, arms=records)
            report['steps'].append(entry)
            print(json.dumps(entry), flush=True)
        require(len(report['steps']) == 8, 'Expected eight real batches')
        restore_source()
        assert_frozen_unchanged(model, frozen, all_keys)
        report.update(passed=True, frozen_state_unchanged=True, source_weights_restored=True,
            actual_discarded_updates=24, trained_weights_saved=False,
            aggregate_final_iou_groups={mode: iou_group_summary(torch.cat(values['source']),
                torch.cat(values['updated'])) for mode, values in aggregate.items()},
            aggregate_fixed_final_loss={mode: dict(mean_change=sum(v['losses']) / len(v['losses']),
                decreased_batches=sum(change < 0 for change in v['losses']), batches=len(v['losses']))
                for mode, v in aggregate.items()})
    finally:
        restore_source()
        model.zero_grad(set_to_none=True)
        handle.remove()
        criterion.loss_boxes = original_boxes
        model.first_sampling_observer = None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = dict(passed=False)
    try:
        run(args, report)
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
