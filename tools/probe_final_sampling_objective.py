#!/usr/bin/env python3
"""Compare all-loss and final-box sampler updates on eight fixed training batches."""
import argparse
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy, box_iou
from tools.preflight_boundary_score import require
from tools.probe_pre_reference_grad import snapshot, assert_same, rng_state, restore_rng
from tools.probe_query_condition_sampling import ConditionObserver
from tools.probe_query_attention import scaled_localization_gradients
from tools.train_boundary_query import criterion_inputs, guard_raw_losses, require_finite
from tools.train_pre_reference_grad import training_objective


@torch.no_grad()
def fixed_pair_iou(boxes, targets, indices):
    """Aligned ordinary-query IoU in the caller's original union matching order."""
    predicted = torch.cat([boxes[i, source].float() for i, (source, _) in enumerate(indices)])
    expected = torch.cat([target['boxes'][destination].float()
                          for target, (_, destination) in zip(targets, indices)])
    iou, _ = box_iou(box_cxcywh_to_xyxy(predicted), box_cxcywh_to_xyxy(expected))
    return torch.diag(iou)


def iou_group_summary(source_iou, updated_iou):
    source, updated = source_iou.detach().double().cpu(), updated_iou.detach().double().cpu()
    require(source.shape == updated.shape and torch.isfinite(source).all()
            and torch.isfinite(updated).all(), 'Invalid fixed-pair IoU values')
    groups = {}
    for name, mask in dict(all=torch.ones_like(source, dtype=torch.bool),
                           lt_0_5=source < .5,
                           **{'0_5_to_0_75': (source >= .5) & (source < .75)},
                           ge_0_75=source >= .75).items():
        delta = (updated - source)[mask]
        groups[name] = dict(matched_query_pairs=int(mask.sum()),
            source_iou_mean=float(source[mask].mean()) if len(delta) else None,
            updated_iou_mean=float(updated[mask].mean()) if len(delta) else None,
            delta_iou_mean=float(delta.mean()) if len(delta) else None,
            improved_fraction=float((delta > 1e-6).double().mean()) if len(delta) else None,
            degraded_fraction=float((delta < -1e-6).double().mean()) if len(delta) else None)
    return groups


def run(args, report):
    from src.misc import dist_utils
    from tools.train_pre_reference_grad import (
        build_model, set_head_training_mode, snapshot_base, assert_base_unchanged, HEAD_WEIGHT)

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
    require([k for k, p in model.named_parameters() if p.requires_grad] == [HEAD_WEIGHT], 'Only We may train')
    require(not model.decoder.pre_reference_grad, 'Initial reference must retain its original detach')
    criterion = cfg.criterion.cuda().train()
    guard_raw_losses(criterion)
    original_boxes = criterion.loss_boxes
    box_calls, matches = [], []

    def capture_boxes(outputs, targets, indices, num_boxes, **kwargs):
        if not box_calls:
            box_calls.append((indices, num_boxes, kwargs))
        return original_boxes(outputs, targets, indices, num_boxes, **kwargs)

    criterion.loss_boxes = capture_boxes
    handle = criterion.matcher.register_forward_hook(lambda m, i, o: matches.append(snapshot(o)))
    report.update(checkpoint_load=provenance, steps=[], transient_state_discarded=True,
        trainable_key=HEAD_WEIGHT, trainable_parameters=weight.numel(), lr=1e-5, clip_max_norm=.1,
        pre_reference_grad=False, complete_criterion_and_matching_unchanged=True,
        fixed_pair_policy='Original final-loss union indices, original normalizer and loss weights',
        grouping='Source final box IoU of fixed union query/GT pairs; a GT may have several queries',
        improved_iou_epsilon=1e-6, geometry_is_training_batch_diagnostic_not_validation=True)
    aggregate = {objective: {'source': [], 'updated': []} for objective in ('all', 'final_boxes')}
    try:
        for step, (samples, targets) in enumerate(loader):
            if step == 8:
                break
            samples = samples.cuda()
            targets = [{k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in t.items()}
                       for t in targets]
            require(tuple(samples.shape) == (2, 3, 640, 640), 'Expected stage2 batch2/640')
            state = rng_state()
            values_reference, records = None, []
            for objective in ('all', 'final_boxes'):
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
                require(observer.events['pre_boxes']['num_denoising'] > 0, 'Probe requires native DN outputs')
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
                all_loss = training_objective(losses, 'all')
                final_grads, _ = scaled_localization_gradients(final_loss, {'weight': weight}, scaler)
                all_grads, _ = scaled_localization_gradients(all_loss, {'weight': weight}, scaler)
                final_gradient, all_gradient = final_grads['weight'], all_grads['weight']
                for name, gradient in (('final', final_gradient), ('all', all_gradient)):
                    require(gradient is not None and torch.isfinite(gradient).all() and gradient.norm() > 0,
                            f'Missing or nonfinite {name} gradient')
                cosine = float(torch.nn.functional.cosine_similarity(
                    final_gradient.flatten(), all_gradient.flatten(), dim=0))
                indices, normalizer, metadata = box_calls[0]
                source_iou = fixed_pair_iou(outputs['pred_boxes'], targets, indices).cpu()
                fixed_before = float(final_loss.detach())
                objective_value = training_objective(losses, objective)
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
                    all_gradient_norm=float(all_gradient.norm()), final_vs_all_gradient_cosine=cosine,
                    objective_value=float(objective_value.detach()), objective_gradient_norm=norm,
                    gradient_was_clipped=norm > .1, parameter_max_change=change,
                    fixed_final_loss_before=fixed_before, original_union_normalizer=normalizer)
                model.first_sampling_observer = None
                observer.clear()
                del outputs, losses, final_loss, all_loss, objective_value, final_grads, all_grads
                del final_gradient, all_gradient, item, inputs
                restore_rng(state)
                with torch.no_grad(), torch.cuda.amp.autocast():
                    updated = model(samples, targets=targets)
                with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
                    fixed_losses = original_boxes(criterion_inputs(updated), targets, indices, normalizer, **metadata)
                    fixed_after = sum(fixed_losses[k] * criterion.weight_dict[k] for k in ('loss_bbox', 'loss_giou'))
                    updated_iou = fixed_pair_iou(updated['pred_boxes'], targets, indices).cpu()
                record.update(fixed_final_loss_after=float(fixed_after),
                              fixed_final_loss_change=float(fixed_after) - fixed_before,
                              final_iou_groups=iou_group_summary(source_iou, updated_iou))
                aggregate[objective]['source'].append(source_iou)
                aggregate[objective]['updated'].append(updated_iou)
                records.append(record)
                assert_base_unchanged(model, frozen)
                del updated, fixed_losses, fixed_after
            entry = dict(batch=step, forward_loss_matching_exact=True, arms=records)
            report['steps'].append(entry)
            print(json.dumps(entry), flush=True)
        require(len(report['steps']) == 8, 'Expected eight real batches')
        with torch.no_grad():
            weight.copy_(source_weight)
        assert_base_unchanged(model, frozen)
        report.update(passed=True, frozen_state_unchanged=True, source_weight_restored=True,
            actual_discarded_updates=16, trained_weights_saved=False,
            aggregate_final_iou_groups={objective: iou_group_summary(
                torch.cat(values['source']), torch.cat(values['updated'])) for objective, values in aggregate.items()})
    finally:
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
