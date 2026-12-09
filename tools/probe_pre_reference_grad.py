#!/usr/bin/env python3
"""Check paired reference gradients on eight real batches; discard all updates."""
import argparse
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.preflight_boundary_score import require
from tools.probe_query_condition_sampling import ConditionObserver
from tools.probe_query_attention import scaled_localization_gradients
from tools.train_boundary_query import criterion_inputs, guard_raw_losses, require_finite
from tools.train_pre_reference_grad import training_objective


def snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: snapshot(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [snapshot(v) for v in value]
    return value


def assert_same(a, b, path='output'):
    if isinstance(a, torch.Tensor):
        require(isinstance(b, torch.Tensor) and torch.equal(a, b.detach().cpu()), path)
    elif isinstance(a, dict):
        require(a.keys() == b.keys(), path + '.keys')
        for k in a:
            assert_same(a[k], b[k], path + '.' + str(k))
    elif isinstance(a, (list, tuple)):
        require(len(a) == len(b), path + '.length')
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, path + '.' + str(i))
    else:
        require(a == b, path)


def rng_state():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3] is not None:
        torch.cuda.set_rng_state_all(state[3])


def run(args, report):
    from src.misc import dist_utils
    # Imported here because the shared IoU tool imports our RNG/snapshot helpers.
    from tools.probe_final_sampling_objective import fixed_pair_iou, iou_group_summary
    from tools.train_pre_reference_grad import (
        build_model, set_head_training_mode, snapshot_base, assert_base_unchanged, HEAD_WEIGHT)

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    dist_utils.setup_seed(0)
    torch.backends.cudnn.benchmark = False
    cfg, model, provenance = build_model(args.config, args.checkpoint)
    cfg.yaml_cfg['train_dataloader'].update(total_batch_size=2, num_workers=0, shuffle=False)
    loader = cfg.train_dataloader
    loader.set_epoch(84)
    model.cuda()
    set_head_training_mode(model)
    frozen = snapshot_base(model)
    weight = dict(model.named_parameters())[HEAD_WEIGHT]
    source = weight.detach().clone()
    require([k for k, p in model.named_parameters() if p.requires_grad] == [HEAD_WEIGHT], 'Only We may train')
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
                  trainable_key=HEAD_WEIGHT, trainable_parameters=weight.numel(), lr=1e-5,
                  objective=args.objective, complete_criterion_and_matching_unchanged=True,
                  backward_losses='All original weighted losses' if args.objective=='all' else
                      'Only original weighted final loss_bbox + loss_giou',
                  reference_gradient_scope='Ordinary initial-reference branch only; DN, iterative references and G5 sampling geometry retain detach',
                  fixed_pair_policy='Original final loss union query/GT indices and normalizer',
                  fixed_pair_losses_are_training_diagnostics_not_validation=True,
                  grouping='Source final box IoU of fixed union query/GT pairs; a GT may have several queries',
                  improved_iou_epsilon=1e-6)
    aggregate = {name:dict(source=[],updated=[]) for name in ('off','on')}
    try:
        for step, (samples, targets) in enumerate(loader):
            if step == 8:
                break
            samples = samples.cuda()
            targets = [{k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
            require(tuple(samples.shape) == (2, 3, 640, 640), 'Expected batch2/640')
            state = rng_state()
            arms = []
            for enabled in (False, True):
                with torch.no_grad():
                    weight.copy_(source)
                model.decoder.pre_reference_grad = enabled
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
                pre = observer.events['pre_boxes']['boxes']
                dn = observer.events['pre_boxes']['num_denoising']
                require(dn > 0, 'Probe requires DN queries')
                for item in [outputs, *outputs['aux_outputs'], *outputs['dn_outputs']]:
                    require(not item['ref_points'].requires_grad, 'FGL reference metadata must remain detached')
                inputs = observer.events['sampling_input']
                require(not inputs['evidence'].requires_grad and not inputs['content'].requires_grad
                        and not inputs['boxes_unact'].requires_grad, 'Frozen C inputs must stay detached')
                values = snapshot(dict(outputs=outputs, losses=losses, matches=matches,
                                       events=observer.events, layers=observer.layers))
                if arms:
                    assert_same(arms[0]['values'], values, 'same_weight_forward')
                loc_loss = losses['loss_bbox'] + losses['loss_giou']
                gradients, _ = scaled_localization_gradients(loc_loss, {'weight': weight, 'pre': pre}, scaler)
                wg, pg = gradients['weight'], gradients['pre']
                require(wg is not None and torch.isfinite(wg).all() and wg.norm() > 0, 'Missing finite We final gradient')
                if enabled:
                    require(pg is not None and torch.isfinite(pg).all() and pg[:, dn:].norm() > 0,
                            'Missing ordinary-query initial-reference gradient')
                    require(pg[:, :dn].count_nonzero() == 0, 'DN reference gradient must be zero')
                else:
                    require(pg is None, 'Original detached reference unexpectedly has a gradient')
                pre_gradient, _ = scaled_localization_gradients(
                    losses['loss_bbox_pre'] + losses['loss_giou_pre'], {'weight': weight}, scaler)
                indices, normalizer, metadata = box_calls[0]
                source_iou = fixed_pair_iou(outputs['pred_boxes'],targets,indices).cpu()
                fixed_before = float(loc_loss.detach())
                objective_value = training_objective(losses,args.objective)
                scaler.scale(objective_value).backward()
                scaler.unscale_(optimizer)
                norm = float(torch.nn.utils.clip_grad_norm_([weight], .1))
                require(math.isfinite(norm) and norm > 0, 'Invalid total gradient')
                calls = []
                update_handle = optimizer.register_step_post_hook(lambda *a: calls.append(True))
                try:
                    scaler.step(optimizer); scaler.update()
                finally:
                    update_handle.remove()
                require(len(calls) == 1, 'AMP skipped diagnostic update')
                change = float((weight.detach() - source).abs().max())
                require(change > 0 and math.isfinite(change), 'No finite We update')
                arm = dict(values=values, final_gradient=wg.cpu(), pre_gradient=pre_gradient['weight'].cpu(),
                           report=dict(enabled=enabled, final_gradient_norm=float(wg.norm()),
                           objective=args.objective, objective_value=float(objective_value.detach()),
                           reference_gradient_norm=0. if pg is None else float(pg[:, dn:].norm()),
                           dn_reference_gradient_zero=True, total_gradient_norm=norm,
                           parameter_max_change=change, fixed_final_loss_before=fixed_before))
                model.first_sampling_observer = None
                observer.clear()
                del outputs, losses, gradients, pre, loc_loss, pg, pre_gradient, objective_value, item, inputs
                restore_rng(state)
                with torch.no_grad(), torch.cuda.amp.autocast():
                    updated = model(samples, targets=targets)
                with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
                    fixed_losses = original_boxes(criterion_inputs(updated), targets, indices, normalizer, **metadata)
                    fixed_after = sum(fixed_losses[k] * criterion.weight_dict[k] for k in ('loss_bbox', 'loss_giou'))
                    updated_iou = fixed_pair_iou(updated['pred_boxes'],targets,indices).cpu()
                arm['report'].update(fixed_final_loss_after=float(fixed_after),
                                     fixed_final_loss_change=float(fixed_after) - fixed_before,
                                     final_iou_groups=iou_group_summary(source_iou,updated_iou))
                name = 'on' if enabled else 'off'
                aggregate[name]['source'].append(source_iou)
                aggregate[name]['updated'].append(updated_iou)
                arms.append(arm)
                del updated, fixed_losses, fixed_after
            a, b = arms
            assert_same(a['pre_gradient'], b['pre_gradient'], 'pre_loss_gradient_unchanged')
            difference = b['final_gradient'] - a['final_gradient']
            require(difference.norm() > 0, 'Opening reference gradient did not affect We')
            record = dict(batch=step, forward_loss_matching_exact=True, pre_loss_gradient_exact=True,
                          arms=[a['report'], b['report']], final_gradient_difference_norm=float(difference.norm()),
                          final_gradient_cosine=float(torch.nn.functional.cosine_similarity(
                              a['final_gradient'].flatten(), b['final_gradient'].flatten(), dim=0)))
            report['steps'].append(record)
            print(json.dumps(record), flush=True)
            assert_base_unchanged(model, frozen)
            del arms, a, b, values, wg
        require(len(report['steps']) == 8, 'Expected eight real batches')
        with torch.no_grad():
            weight.copy_(source)
        assert_base_unchanged(model, frozen)
        report.update(passed=True, frozen_state_unchanged=True, source_weight_restored=True,
                      actual_discarded_updates=16, trained_weights_saved=False,
                      aggregate_final_iou_groups={name:iou_group_summary(
                          torch.cat(values['source']),torch.cat(values['updated']))
                          for name,values in aggregate.items()})
    finally:
        handle.remove()
        criterion.loss_boxes = original_boxes
        model.first_sampling_observer = None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--objective', choices=('all','final_boxes'), default='all')
    return parser.parse_args(argv)


if __name__ == '__main__':
    args = parse_args()
    report = dict(passed=False)
    try:
        run(args, report)
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
