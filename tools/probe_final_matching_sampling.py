#!/usr/bin/env python3
"""Compare union and final-layer matching supervision with the same union denominator."""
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

OBJECTIVES = ('final_boxes', 'final_matched_boxes')
PAIR_SETS = ('final', 'union')


def supervision_sets_differ(final_indices, union_indices):
    require(len(final_indices) == len(union_indices), 'Matching batch sizes differ')
    for final, union in zip(final_indices, union_indices):
        mappings = []
        for queries, targets in (final, union):
            require(len(queries) == len(targets) and len(queries.unique()) == len(queries),
                    'Matching must assign at most one GT to each query')
            mappings.append(dict(zip(queries.tolist(), targets.tolist())))
        if mappings[0] != mappings[1]:
            return True
    return False


def fixed_weighted_box_loss(box_loss, criterion, outputs, targets, indices, normalizer, metadata):
    losses = box_loss(outputs, targets, indices, normalizer, **metadata)
    require_finite(losses, 'fixed_pair_raw_box_losses')
    value = sum(losses[key] * criterion.weight_dict[key] for key in ('loss_bbox', 'loss_giou'))
    require(torch.isfinite(value), 'Nonfinite fixed-pair weighted box loss')
    return value


def run(args, report):
    from src.misc import dist_utils
    from tools.train_pre_reference_grad import (
        build_model, set_head_training_mode, snapshot_base, assert_base_unchanged, HEAD_WEIGHT)
    from tools.final_matching_supervision import FinalMatchingCapture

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
    frozen = snapshot_base(model)
    weight = dict(model.named_parameters())[HEAD_WEIGHT]
    source_weight = weight.detach().clone()
    require([name for name, p in model.named_parameters() if p.requires_grad] == [HEAD_WEIGHT],
            'Only the original sampling projection may train')
    require(not model.decoder.pre_reference_grad, 'Initial reference must retain original detach')
    criterion = cfg.criterion.cuda().train()
    guard_raw_losses(criterion)
    original_boxes = criterion.loss_boxes
    capture = FinalMatchingCapture(criterion)
    matches = []
    handle = criterion.matcher.register_forward_hook(lambda m, i, o: matches.append(snapshot(o)))
    report.update(checkpoint_load=provenance, steps=[], trainable_key=HEAD_WEIGHT,
        trainable_parameters=weight.numel(), lr=1e-5, weight_decay=1.25e-4,
        clip_max_norm=.1, pre_reference_grad=False, transient_state_discarded=True,
        native_criterion_and_matching_unchanged=True,
        backward_matching='Compare original union pairs against native final-layer pairs',
        normalization='Original union cross-rank mean pair count, unchanged in both arms',
        fixed_pair_policy='Each arm evaluated on the same source final pairs and source union pairs',
        grouping='Source final-box IoU within each fixed pair set; groups are never rematched',
        assignment_counts_are_supervision_sets_not_detection_coverage=True,
        geometry_is_training_batch_diagnostic_not_validation=True,
        improved_iou_epsilon=1e-6, supervision_sets_differ=False)
    aggregate = {objective: {name: dict(source=[], updated=[], loss_changes=[]) for name in PAIR_SETS}
                 for objective in OBJECTIVES}
    assignment_totals = {}
    try:
        for step, (samples, targets) in enumerate(loader):
            if step == 8:
                break
            samples = samples.cuda()
            targets = [{k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in target.items()}
                       for target in targets]
            require(tuple(samples.shape) == (2, 3, 640, 640), 'Expected stage2 batch2/640')
            state = rng_state()
            values_reference, pairs_reference, stats_reference, records = None, None, None, []
            for objective in OBJECTIVES:
                with torch.no_grad():
                    weight.copy_(source_weight)
                model.zero_grad(set_to_none=True)
                observer = ConditionObserver()
                model.first_sampling_observer = observer
                optimizer = torch.optim.AdamW([weight], lr=1e-5, weight_decay=1.25e-4)
                scaler = torch.cuda.amp.GradScaler(init_scale=256., growth_interval=10000)
                restore_rng(state)
                capture.begin()
                matches.clear()
                with torch.cuda.amp.autocast():
                    outputs = model(samples, targets=targets)
                with torch.cuda.amp.autocast(enabled=False):
                    outputs_fp32 = criterion_inputs(outputs)
                    native_losses = criterion(outputs_fp32, targets, epoch=84,
                                              step=step, global_step=step, epoch_step=404)
                    matcher_calls = len(matches)
                    own_losses = capture.weighted_losses(outputs_fp32, targets)
                require_finite(native_losses)
                require_finite(own_losses)
                require(len(matches) == matcher_calls, 'Own-pair loss added a matcher call')
                pre = observer.events['pre_boxes']['boxes']
                require(observer.events['pre_boxes']['num_denoising'] > 0, 'Probe requires native DN')
                for item in [outputs, *outputs['aux_outputs'], *outputs['dn_outputs']]:
                    require(not item['ref_points'].requires_grad, 'FGL reference metadata must stay detached')
                inputs = observer.events['sampling_input']
                require(not inputs['evidence'].requires_grad and not inputs['content'].requires_grad
                        and not inputs['boxes_unact'].requires_grad, 'Frozen C inputs must stay detached')
                values = snapshot(dict(outputs=outputs, native_losses=native_losses, own_losses=own_losses,
                                       matches=matches, events=observer.events, layers=observer.layers))
                pair_sets = {'final': snapshot(capture.final_indices), 'union': snapshot(capture.union_indices)}
                normalizer = float(capture.union_normalizer)
                stats = capture.assignment_stats(targets)
                if values_reference is None:
                    values_reference, pairs_reference, stats_reference = values, pair_sets, stats
                    for name, value in stats.items():
                        assignment_totals[name] = assignment_totals.get(name, 0) + value
                    report['supervision_sets_differ'] |= supervision_sets_differ(
                        pair_sets['final'], pair_sets['union'])
                else:
                    assert_same(values_reference, values, 'same_source_forward_native_losses_matching')
                    assert_same(pairs_reference, pair_sets, 'same_source_fixed_pair_sets')
                    assert_same(stats_reference, stats, 'same_source_assignment_counts')
                losses = dict(native_losses, **own_losses)
                union_loss = training_objective(losses, 'final_boxes')
                own_loss = training_objective(losses, 'final_matched_boxes')
                gradients = {}
                for name, loss in (('union', union_loss), ('final', own_loss)):
                    grads, _ = scaled_localization_gradients(loss, {'weight': weight, 'pre': pre}, scaler)
                    require(grads['pre'] is None, 'Final localization acquired initial-reference gradient')
                    gradient = grads['weight']
                    require(gradient is not None and torch.isfinite(gradient).all() and gradient.norm() > 0,
                            f'Missing finite nonzero {name} gradient')
                    gradients[name] = gradient
                cosine = float(torch.nn.functional.cosine_similarity(
                    gradients['union'].flatten(), gradients['final'].flatten(), dim=0))
                fixed_metadata = {name: criterion.get_loss_meta_info('boxes', outputs_fp32, targets, indices)
                                  for name, indices in pair_sets.items()}
                source_ious = {name: fixed_pair_iou(outputs['pred_boxes'], targets, indices).cpu()
                               for name, indices in pair_sets.items()}
                before = {name: float(fixed_weighted_box_loss(original_boxes, criterion, outputs_fp32,
                    targets, indices, normalizer, fixed_metadata[name]).detach())
                          for name, indices in pair_sets.items()}
                objective_value = training_objective(losses, objective)
                scaler.scale(objective_value).backward()
                scaler.unscale_(optimizer)
                require(all(p.grad is None for name, p in model.named_parameters() if name != HEAD_WEIGHT),
                        'Frozen detector parameter received gradient')
                norm = float(torch.nn.utils.clip_grad_norm_([weight], .1))
                require(math.isfinite(norm) and norm > 0, 'Invalid objective gradient')
                calls = []
                step_handle = optimizer.register_step_post_hook(lambda *a: calls.append(True))
                try:
                    scaler.step(optimizer); scaler.update()
                finally:
                    step_handle.remove()
                require(len(calls) == 1, 'AMP skipped diagnostic update')
                change = float((weight.detach()-source_weight).abs().max())
                require(math.isfinite(change) and change > 0, 'No finite sampling update')
                gt_normalizer = max(sum(len(t['labels']) for t in targets), 1)
                record = dict(objective=objective, original_union_normalizer=normalizer,
                    local_gt_normalizer=gt_normalizer,
                    native_gt_normalized_loss_multiplier=normalizer/gt_normalizer,
                    union_gradient_norm=float(gradients['union'].norm()),
                    final_matching_gradient_norm=float(gradients['final'].norm()),
                    union_vs_final_gradient_cosine=cosine,
                    objective_value=float(objective_value.detach()), objective_gradient_norm=norm,
                    gradient_was_clipped=norm > .1, parameter_max_abs_change=change,
                    initial_reference_gradient_absent=True, inactive_gradients_absent=True,
                    matcher_calls=matcher_calls, own_loss_additional_matcher_calls=0,
                    fixed_weighted_loss_before=before)
                model.first_sampling_observer = None
                observer.clear()
                del outputs, outputs_fp32, native_losses, own_losses, losses, union_loss, own_loss
                del pre, grads, gradients, gradient, loss, objective_value, item, inputs
                restore_rng(state)
                with torch.no_grad(), torch.cuda.amp.autocast():
                    updated = model(samples, targets=targets)
                after, iou_groups = {}, {}
                with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
                    updated_fp32 = criterion_inputs(updated)
                    for name, indices in pair_sets.items():
                        after[name] = float(fixed_weighted_box_loss(original_boxes, criterion, updated_fp32,
                            targets, indices, normalizer, fixed_metadata[name]))
                        updated_iou = fixed_pair_iou(updated['pred_boxes'], targets, indices).cpu()
                        iou_groups[name] = iou_group_summary(source_ious[name], updated_iou)
                        aggregate[objective][name]['source'].append(source_ious[name])
                        aggregate[objective][name]['updated'].append(updated_iou)
                        aggregate[objective][name]['loss_changes'].append(after[name]-before[name])
                record.update(fixed_weighted_loss_after=after,
                    fixed_weighted_loss_change={name: after[name]-before[name] for name in PAIR_SETS},
                    fixed_iou_groups=iou_groups)
                records.append(record)
                assert_base_unchanged(model, frozen)
                del updated, updated_fp32, updated_iou
            entry = dict(batch=step, forward_native_loss_matching_exact=True,
                assignment_stats=stats_reference,
                supervision_sets_differ=supervision_sets_differ(pairs_reference['final'], pairs_reference['union']),
                arms=records)
            report['steps'].append(entry)
            print(json.dumps(entry), flush=True)
        require(len(report['steps']) == 8, 'Expected eight real batches')
        with torch.no_grad():
            weight.copy_(source_weight)
        assert_base_unchanged(model, frozen)
        report.update(passed=True, source_weight_restored=True, frozen_state_unchanged=True,
            actual_discarded_updates=16, trained_weights_saved=False, assignment_totals=assignment_totals,
            aggregate_fixed_iou_groups={objective: {name: iou_group_summary(
                torch.cat(values['source']), torch.cat(values['updated'])) for name, values in pair_data.items()}
                for objective, pair_data in aggregate.items()},
            aggregate_fixed_weighted_loss={objective: {name: dict(
                mean_change=sum(values['loss_changes'])/len(values['loss_changes']),
                decreased_batches=sum(change < 0 for change in values['loss_changes']),
                batches=len(values['loss_changes'])) for name, values in pair_data.items()}
                for objective, pair_data in aggregate.items()})
    finally:
        with torch.no_grad():
            weight.copy_(source_weight)
        model.zero_grad(set_to_none=True)
        handle.remove()
        capture.close()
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
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
