#!/usr/bin/env python3
"""Check final-only versus final+ordinary-pre sampler supervision on eight real batches."""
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
from tools.train_pre_reference_grad import training_objective, validate_pre_loss_scale

OBJECTIVES = ('final_boxes', 'final_pre_boxes')
STAGES = ('pre_boxes', 'first_g5', 'final')


def ordinary_stage_boxes(outputs, observer):
    """Observer tensors include DN, while ordinary output dictionaries already exclude it."""
    dn = observer.events['pre_boxes']['num_denoising']
    require(observer.layers[0]['num_denoising'] == dn, 'Stage DN counts differ')
    pre = observer.events['pre_boxes']['boxes'][:, dn:]
    first = observer.layers[0]['boxes'][:, dn:]
    require(pre.shape == first.shape == outputs['pred_boxes'].shape, 'Ordinary stage shapes differ')
    require(torch.equal(pre, outputs['pre_outputs']['pred_boxes']), 'Pre observer DN slice is incorrect')
    return dict(pre_boxes=pre, first_g5=first, final=outputs['pred_boxes'])


def fixed_pair_small_mask(targets, indices):
    """Use original annotation areas supplied by CocoDetection, under stage2 no-crop transforms."""
    areas = []
    for target, (_, gt) in zip(targets, indices):
        area = target.get('area')
        require(isinstance(area, torch.Tensor) and area.ndim == 1
                and len(area) == len(target['labels']) and torch.isfinite(area).all()
                and (area >= 0).all(), 'Annotation areas are missing or not aligned with GT')
        areas.append(area[gt])
    return torch.cat(areas).detach().cpu() < 32**2


def stage_group_summary(source_final_iou, source_stage_iou, updated_stage_iou, small_mask):
    final = source_final_iou.detach().cpu()
    source, updated = source_stage_iou.detach().cpu(), updated_stage_iou.detach().cpu()
    require(final.shape == source.shape == updated.shape == small_mask.shape, 'Stage group sizes differ')
    masks = dict(all=torch.ones_like(final, dtype=torch.bool), lt_0_5=final < .5,
                 **{'0_5_to_0_75': (final >= .5) & (final < .75)}, ge_0_75=final >= .75,
                 small=small_mask.cpu())
    return {name: iou_group_summary(source[mask], updated[mask])['all'] for name, mask in masks.items()}


def run(args, report):
    from src.misc import dist_utils
    from tools.train_pre_reference_grad import (
        build_model, set_head_training_mode, snapshot_base, assert_base_unchanged, HEAD_WEIGHT)

    validate_pre_loss_scale('final_pre_boxes', args.pre_loss_scale)
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    dist_utils.setup_seed(0)
    torch.backends.cudnn.benchmark = False
    cfg, model, provenance = build_model(args.config, args.checkpoint, pre_reference_grad=False)
    data = cfg.yaml_cfg
    require(data['train_dataloader']['collate_fn']['stop_epoch'] == 72
            and data['train_dataloader']['dataset']['transforms']['policy']['epoch'] == 72,
            'Original stage2 no-crop protocol is required for annotation-area groups')
    data['train_dataloader'].update(total_batch_size=2, num_workers=0, shuffle=False)
    loader = cfg.train_dataloader
    loader.set_epoch(84)
    model.cuda()
    set_head_training_mode(model)
    frozen = snapshot_base(model)
    weight = dict(model.named_parameters())[HEAD_WEIGHT]
    source_weight = weight.detach().clone()
    require([k for k, p in model.named_parameters() if p.requires_grad] == [HEAD_WEIGHT], 'Only We may train')
    require(not model.decoder.pre_reference_grad, 'Original initial-reference detach must remain')
    criterion = cfg.criterion.cuda().train()
    guard_raw_losses(criterion)
    original_boxes = criterion.loss_boxes
    box_calls, matches = [], []

    def capture_boxes(outputs, targets, indices, num_boxes, **kwargs):
        box_calls.append((indices, num_boxes, kwargs, outputs['pred_boxes'].detach()))
        return original_boxes(outputs, targets, indices, num_boxes, **kwargs)

    criterion.loss_boxes = capture_boxes
    handle = criterion.matcher.register_forward_hook(lambda m, i, o: matches.append(snapshot(o)))
    report.update(checkpoint_load=provenance, steps=[], transient_state_discarded=True,
        trainable_key=HEAD_WEIGHT, trainable_parameters=weight.numel(), lr=1e-5, clip_max_norm=.1,
        pre_reference_grad=False, complete_criterion_and_matching_unchanged=True,
        fixed_pair_policy='Original shared final/pre union indices and original normalization',
        ordinary_pre_only=True, loss_weights='Original bbox5/GIoU2; final coefficient1, pre scaled as recorded',
        pre_loss_scale=args.pre_loss_scale,
        effective_pre_loss_weights={key+'_pre': args.pre_loss_scale*criterion.weight_dict[key]
                                   for key in ('loss_bbox', 'loss_giou')},
        fixed_loss_diagnostics_unscaled_pre=True,
        grouping='Source final IoU of union query/GT pairs; a GT may occur more than once',
        small_definition='Original CocoDetection annotation area <1024; stage2 no-crop pipeline',
        improved_iou_epsilon=1e-6, geometry_is_training_batch_diagnostic_not_validation=True)
    aggregate = {objective: dict(final=[], small=[], source={stage:[] for stage in STAGES},
                                updated={stage:[] for stage in STAGES}) for objective in OBJECTIVES}
    try:
        for step, (samples, targets) in enumerate(loader):
            if step == 8:
                break
            samples = samples.cuda()
            targets = [{k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
            require(tuple(samples.shape) == (2, 3, 640, 640), 'Expected stage2 batch2/640')
            state = rng_state()
            values_reference, records = None, []
            for objective in OBJECTIVES:
                arm_pre_scale = args.pre_loss_scale if objective == 'final_pre_boxes' else 0.
                with torch.no_grad():
                    weight.copy_(source_weight)
                observer = ConditionObserver()
                model.first_sampling_observer = observer
                optimizer = torch.optim.AdamW([weight], lr=1e-5, weight_decay=1.25e-4)
                scaler = torch.cuda.amp.GradScaler(init_scale=256., growth_interval=10000)
                optimizer.zero_grad(set_to_none=True)
                restore_rng(state)
                box_calls.clear(); matches.clear()
                with torch.cuda.amp.autocast():
                    outputs = model(samples, targets=targets)
                with torch.cuda.amp.autocast(enabled=False):
                    losses = criterion(criterion_inputs(outputs), targets, epoch=84, step=step, global_step=step)
                require_finite(losses)
                pre_tensor = observer.events['pre_boxes']['boxes']
                require(observer.events['pre_boxes']['num_denoising'] > 0, 'Probe requires native DN queries')
                for item in [outputs, *outputs['aux_outputs'], *outputs['dn_outputs']]:
                    require(not item['ref_points'].requires_grad, 'FGL reference metadata must stay detached')
                inputs = observer.events['sampling_input']
                require(not inputs['evidence'].requires_grad and not inputs['content'].requires_grad
                        and not inputs['boxes_unact'].requires_grad, 'Frozen C inputs must stay detached')
                values = snapshot(dict(outputs=outputs, losses=losses, matches=matches,
                                       events=observer.events, layers=observer.layers))
                if values_reference is None:
                    values_reference = values
                else:
                    assert_same(values_reference, values, 'same_weight_forward_loss_matching')
                final_loss = training_objective(losses, 'final_boxes')
                pre_loss = losses['loss_bbox_pre'] + losses['loss_giou_pre']
                final_grads, _ = scaled_localization_gradients(final_loss, {'weight':weight, 'pre':pre_tensor}, scaler)
                pre_grads, _ = scaled_localization_gradients(pre_loss, {'weight':weight}, scaler)
                final_gradient, pre_gradient = final_grads['weight'], pre_grads['weight']
                require(final_grads['pre'] is None, 'Final loss unexpectedly acquired initial-reference gradient')
                for name, gradient in (('final', final_gradient), ('pre', pre_gradient)):
                    require(gradient is not None and torch.isfinite(gradient).all() and gradient.norm() > 0,
                            f'Missing or nonfinite {name} gradient')
                summed_gradient = final_gradient + arm_pre_scale*pre_gradient
                cosine = float(torch.nn.functional.cosine_similarity(
                    final_gradient.flatten(), pre_gradient.flatten(), dim=0))
                indices, normalizer, final_metadata, _ = box_calls[0]
                pre_call = 1+len(outputs['aux_outputs'])
                pre_indices, pre_normalizer, pre_metadata, observed_pre = box_calls[pre_call]
                assert_same(snapshot(indices), pre_indices, 'pre_final_union_matching')
                require(normalizer == pre_normalizer, 'Pre and final normalizers differ')
                require(torch.equal(observed_pre, outputs['pre_outputs']['pred_boxes'].float()),
                        'Captured pre loss does not use ordinary pre boxes')
                stages = ordinary_stage_boxes(outputs, observer)
                source_ious = {stage: fixed_pair_iou(boxes, targets, indices).cpu() for stage, boxes in stages.items()}
                small = fixed_pair_small_mask(targets, indices)
                before = dict(final=float(final_loss.detach()), pre=float(pre_loss.detach()))
                objective_value = training_objective(losses, objective,
                    pre_loss_scale=args.pre_loss_scale if objective == 'final_pre_boxes' else 1.)
                scaler.scale(objective_value).backward()
                scaler.unscale_(optimizer)
                norm = float(torch.nn.utils.clip_grad_norm_([weight], .1))
                require(math.isfinite(norm) and norm > 0, 'Invalid objective gradient')
                calls = []
                update_handle = optimizer.register_step_post_hook(lambda *a: calls.append(True))
                try:
                    scaler.step(optimizer); scaler.update()
                finally:
                    update_handle.remove()
                require(len(calls) == 1, 'AMP skipped diagnostic update')
                change = float((weight.detach() - source_weight).abs().max())
                require(change > 0 and math.isfinite(change), 'No finite We update')
                record = dict(objective=objective, final_gradient_norm=float(final_gradient.norm()),
                    pre_gradient_norm=float(pre_gradient.norm()), final_vs_pre_gradient_cosine=cosine,
                    weighted_pre_gradient_norm=arm_pre_scale*float(pre_gradient.norm()),
                    pre_loss_scale=args.pre_loss_scale if objective == 'final_pre_boxes' else 1.,
                    effective_pre_loss_coefficient=arm_pre_scale,
                    effective_pre_loss_weights={key+'_pre': arm_pre_scale*criterion.weight_dict[key]
                                               for key in ('loss_bbox', 'loss_giou')},
                    algebraic_sum_gradient_norm=float(summed_gradient.norm()),
                    objective_value=float(objective_value.detach()), objective_gradient_norm=norm,
                    gradient_was_clipped=norm > .1, parameter_max_change=change,
                    fixed_weighted_loss_before=before, original_union_normalizer=normalizer,
                    pre_final_union_and_normalizer_equal=True, final_reference_gradient_absent=True)
                observer.clear()
                del outputs, losses, final_loss, pre_loss, objective_value, final_grads, pre_grads
                del final_gradient, pre_gradient, summed_gradient, item, inputs, pre_tensor, stages
                restore_rng(state)
                with torch.no_grad(), torch.cuda.amp.autocast():
                    updated = model(samples, targets=targets)
                updated_stages = ordinary_stage_boxes(updated, observer)
                for event, keys in (('sampling_input', ('evidence','content','boxes_unact','selected_indices')),
                                    ('first_attention', ('original_locations','attention_weights'))):
                    for key in keys:
                        assert_same(values['events'][event][key], observer.events[event][key],
                                    'updated_protected_input.'+event+'.'+key)
                delta_change = float((observer.events['sampling_input']['delta_pixels'].detach().cpu()
                                      - values['events']['sampling_input']['delta_pixels']).abs().max())
                require(math.isfinite(delta_change) and delta_change > 0, 'Update did not change actual sampling offsets')
                with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
                    after = {}
                    for stage, metadata in (('final', final_metadata), ('pre_boxes', pre_metadata)):
                        fixed_losses = original_boxes({'pred_boxes':updated_stages[stage].float()},
                                                      targets, indices, normalizer, **metadata)
                        after['pre' if stage == 'pre_boxes' else 'final'] = float(sum(
                            fixed_losses[k]*criterion.weight_dict[k] for k in ('loss_bbox','loss_giou')))
                    updated_ious = {stage: fixed_pair_iou(boxes, targets, indices).cpu()
                                    for stage, boxes in updated_stages.items()}
                record.update(fixed_weighted_loss_after=after,
                    fixed_weighted_loss_change={key:after[key]-before[key] for key in before},
                    fixed_objective_after=after['final']+arm_pre_scale*after['pre'],
                    fixed_objective_change=(after['final']+arm_pre_scale*after['pre']
                                            -record['objective_value']),
                    protected_inputs_exact=True, sampling_max_change_pixels=delta_change,
                    stages={stage: stage_group_summary(source_ious['final'], source_ious[stage],
                                                      updated_ious[stage], small) for stage in STAGES})
                aggregate[objective]['final'].append(source_ious['final'])
                aggregate[objective]['small'].append(small)
                for stage in STAGES:
                    aggregate[objective]['source'][stage].append(source_ious[stage])
                    aggregate[objective]['updated'][stage].append(updated_ious[stage])
                records.append(record)
                assert_base_unchanged(model, frozen)
                observer.clear()
                del updated, updated_stages, fixed_losses
            entry = dict(batch=step, forward_loss_matching_exact=True, arms=records)
            report['steps'].append(entry)
            print(json.dumps(entry), flush=True)
        require(len(report['steps']) == 8, 'Expected eight real batches')
        with torch.no_grad():
            weight.copy_(source_weight)
        assert_base_unchanged(model, frozen)
        report.update(passed=True, frozen_state_unchanged=True, source_weight_restored=True,
            actual_discarded_updates=16, trained_weights_saved=False,
            aggregate_stages={objective: {stage: stage_group_summary(torch.cat(values['final']),
                torch.cat(values['source'][stage]), torch.cat(values['updated'][stage]),
                torch.cat(values['small'])) for stage in STAGES} for objective, values in aggregate.items()})
    finally:
        handle.remove()
        criterion.loss_boxes = original_boxes
        model.first_sampling_observer = None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pre-loss-scale', type=float, default=1.)
    args = parser.parse_args()
    report = dict(passed=False)
    try:
        run(args, report)
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
