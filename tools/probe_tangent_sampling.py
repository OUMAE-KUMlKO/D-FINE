#!/usr/bin/env python3
"""Discard three AMP tangent-detail updates after frozen-source identity and gradient checks."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.preflight_boundary_score import FrontendCapture, audit_frontend, audit_training_output, require, validate_losses
from tools.probe_boundary_first_sampling import audit_sampling_observation
from tools.probe_query_condition_sampling import ConditionObserver, localization_gradient_report
from tools.evaluate_query_condition_sampling import compare_conditions
from tools.train_boundary_query import criterion_inputs, guard_raw_losses


def audit_tangent_observation(inputs, attention):
    evidence, detail = inputs['evidence'], inputs['tangent_detail']
    require(evidence.shape[1:] == (300, 4, 3, 32), 'Unexpected selected boundary evidence shape')
    require(detail.shape == (*evidence.shape[:2], 4, 3, 3, 32), 'Unexpected selected tangent detail shape')
    require(bool(torch.isfinite(detail).all()), 'Nonfinite selected tangent detail')
    require(not evidence.requires_grad and not detail.requires_grad
            and not inputs['content'].requires_grad and not inputs['boxes_unact'].requires_grad,
            'Frozen evidence, tangent detail, query and coarse reference must stay detached')
    require(torch.equal(attention['original_attention_weights'], attention['attention_weights']),
            'Tangent sampling may not reweight attention')
    return dict(audit_sampling_observation(inputs, attention),
                tangent_detail_shape=list(detail.shape), tangent_detail_finite_detached=True,
                attention_weights_original=True)


def _frontend_snapshot(output):
    result = {key: value.detach().cpu().clone() for key, value in output.items() if isinstance(value, torch.Tensor)}
    result.update({'pool.' + key: value.detach().cpu().clone() for key, value in output['pool'].items()
                   if isinstance(value, torch.Tensor)})
    return result


def _compare_frontend(on, off):
    require(on.keys() == off.keys(), 'Tangent ON/OFF changed front-end fields')
    for key in on:
        require(torch.equal(on[key], off[key]), f'Tangent ON/OFF changed front-end {key}')


@torch.no_grad()
def _paired_observations(model, samples, amp=False):
    head = model.first_sampling_head
    previous = (model.first_sampling_enabled, head.tangent_enabled, model.first_sampling_observer)
    training = [(module, module.training) for module in model.modules()]
    flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    results, current = [], {}
    def frontend(_module, _inputs, output):
        current['frontend'] = _frontend_snapshot(output)
    def qpos(_module, _inputs, output):
        if 'qpos' not in current:
            current['qpos'] = output.detach().cpu().clone()
    handles = [model.frontend.register_forward_hook(frontend),
               model.decoder.query_pos_head.register_forward_hook(qpos)]
    try:
        model.eval().requires_grad_(False)
        model.first_sampling_enabled = True
        for enabled in (True, False):
            current.clear()
            observer = ConditionObserver(detached=True)
            head.tangent_enabled, model.first_sampling_observer = enabled, observer
            with torch.autocast(device_type=samples.device.type, enabled=amp):
                output = model(samples)
            audit_tangent_observation(observer.events['sampling_input'], observer.events['first_attention'])
            results.append((observer, {key: output[key].detach().cpu().clone()
                                       for key in ('pred_boxes', 'pred_logits')},
                            current['frontend'], current['qpos']))
        _compare_frontend(results[0][2], results[1][2])
        return results
    finally:
        for handle in handles:
            handle.remove()
        model.first_sampling_enabled, head.tangent_enabled, model.first_sampling_observer = previous
        for parameter, flag in flags:
            parameter.requires_grad_(flag)
        for module, flag in training:
            module.training = flag


def check_initial_identity(model, samples):
    on, off = _paired_observations(model, samples)
    for event, keys in (
        ('sampling_input', ('evidence', 'tangent_detail', 'content', 'boxes_unact', 'selected_indices', 'delta_pixels')),
        ('first_attention', ('original_locations', 'locations', 'attention_weights', 'output')),
        ('pre_boxes', ('boxes',))):
        for key in keys:
            require(torch.equal(on[0].events[event][key], off[0].events[event][key]),
                    f'Zero tangent projection changed {event}.{key}')
    require(torch.equal(on[3], off[3]), 'Zero tangent projection changed first query position encoding')
    require(set(on[0].layers) == set(off[0].layers) == set(range(6)), 'Expected all six decoder layers')
    for index in range(6):
        require(torch.equal(on[0].layers[index]['boxes'], off[0].layers[index]['boxes']),
                f'Zero tangent projection changed decoder layer {index}')
    for key in on[1]:
        require(torch.equal(on[1][key], off[1][key]), f'Zero tangent projection changed final {key}')
    return dict(passed=True, all_six_layers_exact=True, final_predictions_exact=True,
        frontend_pool_exact=True, selection_content_coarse_evidence_exact=True,
        first_sampling_preserved=True, input_shape=list(samples.shape),
        original_sampling_max_abs_pixels=float(off[0].events['sampling_input']['delta_pixels'].abs().max()))


def _sampling_snapshot(result):
    observer, _output, frontend, qpos = result
    return dict(observer.events['sampling_input'], **observer.events['first_attention'],
                enc_logits=frontend['enc_logits'], qpos=qpos)


def check_trained_intervention(model, samples, amp=False):
    on, off = _paired_observations(model, samples, amp)
    current, original = _sampling_snapshot(on), _sampling_snapshot(off)
    checks, values = compare_conditions(current, original, tuple(samples.shape[-2:]))
    checks['tangent_detail_equal'] = torch.equal(current['tangent_detail'], original['tangent_detail'])
    checks['frontend_pool_exact'] = True  # _paired_observations checks every exported tensor.
    require(all(checks.values()), f'Tangent sampling changed protected inputs: {checks}')
    maximum = float(values['displacement_max_abs_px'].max())
    require(math.isfinite(maximum) and maximum > 0, 'Updated tangent projection did not affect first stride8 positions')
    return dict(passed=True, precision='AMP' if amp else 'FP32', checks=checks,
        max_sampling_difference_pixels=maximum,
        max_pixel_conversion_error=float(values['pixel_conversion_max_error'].max()),
        mean_cross_attention_relative_l2=float(values['cross_attention_relative_l2'].mean()))


def run(config, checkpoint, report):
    from src.misc import dist_utils
    from tools.train_tangent_sampling import build_model, set_head_training_mode, snapshot_base, assert_base_unchanged, HEAD_WEIGHT

    require(int(os.environ.get('WORLD_SIZE', 1)) == 1, 'Preflight requires one GPU process')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist_utils.setup_seed(0)
    torch.backends.cudnn.benchmark = False
    cfg, model, provenance = build_model(config, checkpoint)
    cfg.yaml_cfg['train_dataloader'].update(total_batch_size=2, num_workers=0, shuffle=False)
    loader = cfg.train_dataloader
    loader.set_epoch(84)
    iterator = iter(loader)
    samples, targets = next(iterator)
    require(tuple(samples.shape) == (2, 3, 640, 640), 'Expected stage2 batch2/640 preflight')
    model.to(device)
    frozen = snapshot_base(model)
    report.update(checkpoint_load=provenance, seed=0, steps=[], transient_state_discarded=True,
        trained_weights_saved=False, training_input_shape=list(samples.shape), amp_initial_scale=256,
        bn_policy='eval', head_lr=1e-4, original_first_sampling_preserved=True)
    report['initial_identity'] = check_initial_identity(model, samples.to(device))
    assert_base_unchanged(model, frozen)
    set_head_training_mode(model)
    criterion = cfg.criterion.to(device).train()
    guard_raw_losses(criterion)
    head = model.first_sampling_head
    weight = head.tangent_projection.weight
    require(head.tangent_enabled and model.first_sampling_enabled, 'Both tangent term and original sampling must be ON')
    require([name for name, parameter in model.named_parameters() if parameter.requires_grad] == [HEAD_WEIGHT],
            'Only tangent projection may be trainable')
    require(tuple(weight.shape) == (48, 1152) and weight.numel() == 55296,
            'Expected exactly 55296 new tangent weights')
    require(not bool(weight.count_nonzero()), 'New tangent projection must initialize at zero')
    optimizer = torch.optim.AdamW([weight], lr=1e-4, weight_decay=1.25e-4, betas=(.9, .999))
    scaler = torch.cuda.amp.GradScaler(init_scale=256, growth_interval=2000)
    capture, observer = FrontendCapture(), ConditionObserver()
    handle = model.frontend.register_forward_hook(capture)
    previous = model.first_sampling_observer
    model.first_sampling_observer = observer
    torch.cuda.reset_peak_memory_stats(device)
    try:
        for step in range(3):
            if step:
                samples, targets = next(iterator)
            samples = samples.to(device)
            targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                        for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            capture.clear(); observer.clear()
            with torch.cuda.amp.autocast():
                output = model(samples, targets=targets)
            with torch.cuda.amp.autocast(enabled=False):
                losses = criterion(criterion_inputs(output), targets, epoch=84, step=step, global_step=step)
            validate_losses(losses)
            audit = dict(audit_frontend(capture.result), **audit_training_output(output, capture.result))
            inputs, attention = observer.events['sampling_input'], observer.events['first_attention']
            sampling = audit_tangent_observation(inputs, attention)
            require(sampling['dn_queries'] > 0, 'Preflight must include original DN slots')
            gradients = localization_gradient_report(losses, weight, scaler)
            before = weight.detach().clone()
            total = sum(losses.values())
            scaler.scale(total).backward(); scaler.unscale_(optimizer)
            norm = float(weight.grad.detach().float().norm()) if weight.grad is not None else 0.
            require(math.isfinite(norm) and norm > 0, 'Total tangent gradient missing or nonfinite')
            torch.nn.utils.clip_grad_norm_([weight], .1)
            calls = []
            hook = optimizer.register_step_post_hook(lambda *args: calls.append(True))
            try:
                scaler.step(optimizer); scaler.update()
            finally:
                hook.remove()
            require(len(calls) == 1, 'AMP skipped a real preflight optimizer update')
            change = float((weight.detach() - before).abs().max())
            require(math.isfinite(change) and change > 0, 'Tangent projection did not update')
            with torch.no_grad(), torch.cuda.amp.autocast():
                new_delta = head(inputs['evidence'], tangent_detail=inputs['tangent_detail'])
            delta_change = float((new_delta - inputs['delta_pixels'].detach()).abs().max())
            require(math.isfinite(delta_change) and delta_change > 0, 'Tangent update did not change sampling output')
            assert_base_unchanged(model, frozen)
            report['steps'].append(dict(step=step, loss=float(total.detach()), optimizer_updated=True,
                localization=gradients, total_gradient_norm=norm, parameter_max_change=change,
                sampling_max_change_pixels=delta_change, amp_scale=scaler.get_scale(), sampling=sampling,
                frozen_state_unchanged=True, **audit))
            capture.clear(); observer.clear()
            del output, losses, total, inputs, attention, before, new_delta
        handle.remove()
        handle = None
        report['trained_interventions'] = [check_trained_intervention(model, samples, amp=amp) for amp in (False, True)]
        assert_base_unchanged(model, frozen)
        report.update(passed=True, frozen_state_unchanged=True, actual_optimizer_updates=3,
            peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 1024**2)
    finally:
        model.first_sampling_observer = previous
        if handle is not None:
            handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = dict(passed=False, config=str(args.config.resolve()), checkpoint=str(args.checkpoint.resolve()))
    try:
        run(args.config, args.checkpoint, report)
    except Exception as error:
        report.update(passed=False, error=f'{type(error).__name__}: {error}')
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
