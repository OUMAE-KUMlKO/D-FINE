#!/usr/bin/env python3
"""Discard three real AMP point-weight updates after identity and localization audits."""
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
from tools.train_boundary_query import criterion_inputs, guard_raw_losses


def mass_tolerance(dtype):
    if dtype == torch.float16:
        return dict(atol=2e-4, rtol=2e-3)
    if dtype == torch.bfloat16:
        return dict(atol=2e-3, rtol=2e-2)
    return dict(atol=2e-7, rtol=2e-6)


def weight_invariants(original, changed, bias, num_denoising=0):
    require(original.shape == changed.shape and original.shape[-1] == 12,
            'Expected original and changed attention weights with 12 points')
    require(bias.shape == (*original.shape[:-1], 3), 'Expected three biases per attention head')
    dn = int(num_denoising)
    tolerance = mass_tolerance(original.dtype)
    old_mass = original[..., :3].double().sum(-1)
    new_mass = changed[..., :3].double().sum(-1)
    error = (new_mass - old_mass).abs()
    checks = dict(
        weights_finite=bool(torch.isfinite(original).all() and torch.isfinite(changed).all()),
        weights_nonnegative=bool((original >= 0).all() and (changed >= 0).all()),
        bias_finite_bounded=bool(torch.isfinite(bias).all() and (bias.abs() <= 2.).all()),
        dn_bias_zero=bool((bias[:, :dn] == 0).all()),
        dn_weights_unchanged=torch.equal(original[:, :dn], changed[:, :dn]),
        other_level_weights_unchanged=torch.equal(original[..., 3:], changed[..., 3:]),
        stride8_mass_conserved=bool((error <= tolerance['atol'] + tolerance['rtol'] * old_mass.abs()).all()))
    return checks, dict(mass_max_abs_error=float(error.max()),
        mass_max_relative_error=float((error / old_mass.abs().clamp_min(1e-12)).max()),
        dtype=str(original.dtype), mass_tolerance=tolerance)


def audit_weight_observation(inputs, attention):
    sampling = audit_sampling_observation(inputs, attention)
    bias, padded_bias = inputs['weight_bias'], attention['first_weight_bias']
    require(bias.shape == (*inputs['evidence'].shape[:2], 8, 3), 'Unexpected new weight bias shape')
    dn = int(attention['num_denoising'])
    require(torch.equal(padded_bias[:, dn:], bias), 'DN padding changed the selected-query weight bias')
    checks, values = weight_invariants(attention['original_attention_weights'],
                                       attention['attention_weights'], padded_bias, dn)
    require(all(checks.values()), f'Point-weight protection failed: {checks}')
    return dict(**sampling, weight_checks=checks, **values,
                max_abs_weight_bias=float(bias.detach().abs().max()))


@torch.no_grad()
def _paired_observations(model, samples, amp=False):
    previous = (model.first_sampling_enabled, model.first_weight_enabled, model.first_sampling_observer)
    training = [(module, module.training) for module in model.modules()]
    flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    results = []
    try:
        model.eval().requires_grad_(False)
        model.first_sampling_enabled = True
        for enabled in (True, False):
            observer = ConditionObserver(detached=True)
            model.first_weight_enabled, model.first_sampling_observer = enabled, observer
            with torch.autocast(device_type=samples.device.type, enabled=amp):
                output = model(samples)
            audit_weight_observation(observer.events['sampling_input'], observer.events['first_attention'])
            results.append((observer, {key: output[key].detach().cpu().clone()
                                       for key in ('pred_boxes', 'pred_logits')}))
        return results
    finally:
        model.first_sampling_enabled, model.first_weight_enabled, model.first_sampling_observer = previous
        for parameter, flag in flags:
            parameter.requires_grad_(flag)
        for module, flag in training:
            module.training = flag


def _snapshot(observer):
    return dict(observer.events['sampling_input'], **observer.events['first_attention'])


def check_initial_identity(model, samples):
    results = _paired_observations(model, samples)
    on, off = results
    for event, keys in (
        ('sampling_input', ('evidence', 'content', 'boxes_unact', 'selected_indices', 'delta_pixels', 'weight_bias')),
        ('first_attention', ('original_locations', 'locations', 'original_attention_weights', 'attention_weights', 'output')),
        ('pre_boxes', ('boxes',))):
        for key in keys:
            require(torch.equal(on[0].events[event][key], off[0].events[event][key]),
                    f'Zero point weights changed {event}.{key}')
    require(bool((on[0].events['sampling_input']['weight_bias'] == 0).all()), 'Initial weight bias must be zero')
    require(set(on[0].layers) == set(off[0].layers) == set(range(6)), 'Expected all six decoder layers')
    for index in range(6):
        require(torch.equal(on[0].layers[index]['boxes'], off[0].layers[index]['boxes']),
                f'Zero point weights changed decoder layer {index}')
    for key in on[1]:
        require(torch.equal(on[1][key], off[1][key]), f'Zero point weights changed final {key}')
    return dict(passed=True, all_six_layers_exact=True, final_predictions_exact=True,
        selection_content_coarse_evidence_exact=True, first_sampling_preserved=True,
        input_shape=list(samples.shape))


def check_trained_intervention(model, samples, amp=False):
    from tools.evaluate_boundary_point_weight import compare_point_weights

    on, off = _paired_observations(model, samples, amp)
    checks, _ = compare_point_weights(_snapshot(on[0]), _snapshot(off[0]), tuple(samples.shape[-2:]),
                                     include_frontend_hooks=False)
    require(all(checks.values()), f'Trained weight intervention changed protected inputs: {checks}')
    attention = on[0].events['first_attention']
    _, mass = weight_invariants(attention['original_attention_weights'], attention['attention_weights'],
                               attention['first_weight_bias'])
    return dict(passed=True, precision='AMP' if amp else 'FP32', checks=checks, **mass)


def run(config, checkpoint, report):
    from src.misc import dist_utils
    from tools.train_boundary_point_weight import build_model, set_head_training_mode, snapshot_base, assert_base_unchanged, HEAD_WEIGHT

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
        bn_policy='eval', head_lr=1e-4, first_sampling_preserved=True,
        mass_tolerances={str(dtype): mass_tolerance(dtype) for dtype in (torch.float32, torch.float16, torch.bfloat16)})
    report['initial_identity'] = check_initial_identity(model, samples.to(device))
    assert_base_unchanged(model, frozen)
    set_head_training_mode(model)
    criterion = cfg.criterion.to(device).train()
    guard_raw_losses(criterion)
    weight = model.first_weight_head.projection.weight
    require([name for name, parameter in model.named_parameters() if parameter.requires_grad] == [HEAD_WEIGHT],
            'Only point-weight projection may be trainable')
    require(tuple(weight.shape) == (24, 384) and weight.numel() == 9216, 'Expected exactly 9216 new weights')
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
            require(inputs['evidence'].shape == (2, 300, 4, 3, 32), 'Unexpected shared boundary evidence shape')
            require(not inputs['evidence'].requires_grad and not inputs['content'].requires_grad
                    and not inputs['boxes_unact'].requires_grad, 'Frozen evidence, query and reference must stay detached')
            weighting = audit_weight_observation(inputs, attention)
            require(weighting['dn_queries'] > 0, 'Preflight must include original DN slots')
            if step:
                require(weighting['max_abs_weight_bias'] > 0, 'Updated point head must produce nonzero bias')
            gradients = localization_gradient_report(losses, weight, scaler)
            before = weight.detach().clone()
            total = sum(losses.values())
            scaler.scale(total).backward(); scaler.unscale_(optimizer)
            norm = float(weight.grad.detach().float().norm()) if weight.grad is not None else 0.
            require(math.isfinite(norm) and norm > 0, 'Total gradient missing or nonfinite')
            torch.nn.utils.clip_grad_norm_([weight], .1)
            calls = []
            hook = optimizer.register_step_post_hook(lambda *args: calls.append(True))
            try:
                scaler.step(optimizer); scaler.update()
            finally:
                hook.remove()
            require(len(calls) == 1, 'AMP skipped a real preflight optimizer update')
            change = float((weight.detach() - before).abs().max())
            require(math.isfinite(change) and change > 0, 'Point-weight projection did not update')
            with torch.no_grad(), torch.cuda.amp.autocast():
                new_bias = model.first_weight_head(inputs['evidence'])
            bias_change = float((new_bias - inputs['weight_bias'].detach()).abs().max())
            require(math.isfinite(bias_change) and bias_change > 0, 'Point-weight bias did not change after update')
            assert_base_unchanged(model, frozen)
            report['steps'].append(dict(step=step, loss=float(total.detach()), optimizer_updated=True,
                localization=gradients, total_gradient_norm=norm, parameter_max_change=change,
                bias_max_change=bias_change, amp_scale=scaler.get_scale(), weighting=weighting,
                frozen_state_unchanged=True, **audit))
            capture.clear(); observer.clear()
            del output, losses, total, inputs, attention, before, new_bias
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
