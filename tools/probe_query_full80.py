#!/usr/bin/env python3
"""Discardable three-step, batch2/800 AMP preflight for fresh full80 detectors."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.preflight_boundary_score import (
    FrontendCapture, audit_frontend, audit_training_output, require, validate_losses,
)
from tools.probe_boundary_first_sampling import Observer, audit_sampling_observation
from tools.train_boundary_query import criterion_inputs, guard_raw_losses


def audit_initial_head(model, variant):
    if variant == 'sampling':
        head = model.first_sampling_head
        require(head.projection.weight.requires_grad, 'Sampling projection must be trainable')
        require(not bool(head.projection.weight.count_nonzero()), 'Sampling W must initially be zero')
        require(model.first_sampling_enabled and head.max_pixels == 2., 'Expected active two-pixel sampling')
        require(model.frontend.content_head is None, 'Sampling must retain the original C query content')
        return dict(sampling_weight_zero=True, sampling_max_pixels=2.)
    require(variant == 'v256', 'Unknown full80 variant')
    frontend, head = model.frontend, model.frontend.content_head
    require(frontend.content_attention_value_source == 'feature' and head.value_projection.in_features == 256,
            'V256 requires 256-channel feature values')
    require(frontend.content_attention_fixed_mass is None and head.fixed_boundary_mass is None,
            'V256 must use freely learned attention mass')
    require(head.semantic_bias.requires_grad, 'V256 semantic bias must be trainable')
    bias = float(head.semantic_bias.detach())
    require(math.isclose(bias, math.log(99.), rel_tol=0., abs_tol=1e-6),
            'V256 semantic bias must initially be log(99)')
    return dict(attention_value_source='feature', value_channels=256, attention_fixed_mass=None,
                semantic_bias=bias, semantic_bias_trainable=True)


def head_gradient_report(parameters):
    """Only the new head family must receive finite, nonzero total-loss gradients.

    Fresh bbox heads are zero initialized. Individual Q/K weights and localization
    paths may therefore have zero gradients at startup; these are not failures.
    """
    norms = {}
    for name, parameter in parameters.items():
        gradient = parameter.grad
        require(gradient is None or bool(torch.isfinite(gradient).all()), f'Nonfinite head gradient: {name}')
        norms[name] = 0. if gradient is None else float(gradient.detach().float().norm())
    total = math.sqrt(sum(value * value for value in norms.values()))
    require(math.isfinite(total) and total > 0, 'New head family total gradient must be finite and nonzero')
    return dict(total_norm=total, parameter_norms=norms)


def parameter_changes(parameters, before, require_weight_update=False):
    changes = {name: float((value.detach() - before[name]).abs().max()) for name, value in parameters.items()}
    require(all(math.isfinite(value) for value in changes.values()), 'Nonfinite head parameter change')
    if require_weight_update:
        require(any(name.endswith('weight') and change > 0 for name, change in changes.items()),
                'New head weight did not change across three training steps')
    return changes


def audit_warmup(optimizer, warmup, step):
    require(warmup is not None and warmup.warmup_duration == 500, 'Expected native 500-step warmup')
    require(warmup.last_step == step, 'Unexpected native warmup position')
    rates = [float(group['lr']) for group in optimizer.param_groups]
    expected = [base * (step + 1) / 500 for base in warmup.warmup_end_values]
    require(len(rates) == len(expected) and all(
        actual > 0 and math.isclose(actual, target, rel_tol=1e-12, abs_tol=0.)
        for actual, target in zip(rates, expected)), 'Native warmup must start at base_lr/500')
    return rates


def step_optimizer(optimizer, scaler, warmup):
    """Observe the actual optimizer call, not just a nondecreasing AMP scale."""
    called = []
    handle = optimizer.register_step_post_hook(lambda *args: called.append(True))
    scale_before = float(scaler.get_scale())
    try:
        scaler.step(optimizer)
        scaler.update()
    finally:
        handle.remove()
    scale_after = float(scaler.get_scale())
    require(len(called) == 1 and scale_after >= scale_before, 'AMP skipped a preflight optimizer update')
    warmup.step()
    optimizer_step = max(int(state.get('step', 0)) for state in optimizer.state.values())
    return dict(optimizer_updated=True, scaler_updated=True, optimizer_step=optimizer_step,
                amp_scale_before=scale_before, amp_scale_after=scale_after)


def audit_variant_output(model, result, variant, observer):
    if variant == 'sampling':
        audit = audit_frontend(result)
        inputs = observer.events['sampling_input']
        require(inputs['evidence'].requires_grad, 'Sampling evidence must remain differentiable')
        require(not inputs['content'].requires_grad and not inputs['boxes_unact'].requires_grad,
                'Sampling query content and coarse references must remain detached')
        return dict(audit, sampling=audit_sampling_observation(inputs, observer.events['first_attention']))
    pool = result['pool']
    # The original content is detached; attention's replacement is differentiable.
    audit = audit_frontend(dict(result, content=pool['content_original']))
    evidence, values = pool['content_attention_samples'], pool['content_attention_value_samples']
    require(evidence.shape[1:] == (300, 4, 3, 3, 32), 'Unexpected V256 key evidence shape')
    require(values.shape == (*evidence.shape[:-1], 256), 'Unexpected V256 feature value shape')
    require(evidence.requires_grad and values.requires_grad and result['content'].requires_grad,
            'V256 attention evidence/content must remain differentiable')
    weights = pool['content_attention_weights']
    require(weights.shape == (*evidence.shape[:2], 37) and bool(torch.isfinite(weights).all()),
            'Invalid V256 attention weights')
    return dict(audit, original_content_and_references=True, reconstructed_content_requires_grad=True,
                key_sample_channels=32, value_sample_channels=256, attention_fixed_mass=None,
                boundary_mass_mean=float(weights[..., 1:].detach().float().sum(-1).mean()))


@torch.no_grad()
def audit_inference(model, samples):
    # Native encoder positional caches are configured for 640 in eval mode.
    model.eval()
    images = F.interpolate(samples, size=(640, 640), mode='bilinear', align_corners=False)
    with torch.cuda.amp.autocast():
        output = model(images)
    for key in ('pred_logits', 'pred_boxes'):
        require(output[key].shape[:2] == (2, 300), f'Unexpected no-GT inference {key} shape')
        require(bool(torch.isfinite(output[key]).all()), f'Nonfinite no-GT inference {key}')
    return dict(passed=True, input_shape=list(images.shape), targets_supplied=False, ordinary_queries=300)


def run(config, initialization, variant, report):
    from tools.train_query_full80 import build_fresh_model, validate_optimizer

    require(int(os.environ.get('WORLD_SIZE', 1)) == 1, 'Full80 preflight requires one GPU process')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    cfg, model, provenance = build_fresh_model(config, initialization, variant)
    report.update(initialization=provenance, variant=variant, steps=[], amp_initial_scale=256,
                  seed=0, criterion_fp32=True, raw_loss_guard=True, bn_policy='native_train',
                  transient_state_discarded=True, trained_weights_saved=False)
    report['initial_head'] = audit_initial_head(model, variant)
    require(cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] == 0, 'DDF must remain zero')
    if cfg.sync_bn:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        cfg._model = model
    model.to(device).train()
    batchnorms = {name: module for name, module in model.named_modules()
                  if isinstance(module, nn.modules.batchnorm._BatchNorm)}
    require(all(module.training for module in batchnorms.values()), 'Native BatchNorm must remain in train mode')
    report['batchnorm'] = dict(training=True, module_count=len(batchnorms),
        sync_batchnorm_count=sum(isinstance(module, nn.SyncBatchNorm) for module in batchnorms.values()),
        frozen_batchnorm_count=sum(type(module).__name__ == 'FrozenBatchNorm2d' for module in model.modules()))
    prefix = 'first_sampling_head.' if variant == 'sampling' else 'frontend.content_head.'
    parameters = {name: value for name, value in model.named_parameters() if name.startswith(prefix)}
    require(bool(parameters) and all(value.requires_grad for value in parameters.values()),
            'All new-head parameters must be trainable')
    initial_parameters = {name: value.detach().clone() for name, value in parameters.items()}
    criterion = cfg.criterion.to(device).train()
    guard_raw_losses(criterion)
    optimizer, scheduler = cfg.optimizer, cfg.lr_scheduler
    warmup, scaler = cfg.lr_warmup_scheduler, cfg.scaler
    validate_optimizer(model, optimizer)
    require(scheduler.optimizer is optimizer, 'Native scheduler uses a different optimizer')
    require(scaler is not None and scaler.is_enabled() and scaler.get_scale() == 256,
            'Expected enabled native AMP scaler with initial scale 256')
    memberships = [id(value) for group in optimizer.param_groups for value in group['params']]
    require(all(memberships.count(id(value)) == 1 for value in parameters.values()),
            'New head must occur exactly once in the native optimizer')
    clip_max_norm = float(cfg.clip_max_norm)
    require(clip_max_norm == .1, 'Expected native gradient clipping at 0.1')
    report.update(head_prefix=prefix, clip_max_norm=clip_max_norm, loss_ddf_weight=0,
                  warmup_duration=warmup.warmup_duration,
                  optimizer_groups=[dict(base_lr=float(base), weight_decay=float(group['weight_decay']),
                      parameters=sum(parameter.numel() for parameter in group['params']))
                      for base, group in zip(warmup.warmup_end_values, optimizer.param_groups)])
    loader_options = cfg.yaml_cfg['train_dataloader']
    loader_options.pop('batch_size', None)
    loader_options.update(total_batch_size=2, num_workers=0, shuffle=False, drop_last=True)
    loader = cfg.train_dataloader
    loader.set_epoch(0)
    loader.collate_fn.scales = [800]
    loader.generator = torch.Generator().manual_seed(0)
    # Match the runner's fresh training/data RNG reset after all object creation.
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    batches = iter(loader)
    capture, observer = FrontendCapture(), Observer()
    handle = model.frontend.register_forward_hook(capture)
    if variant == 'sampling':
        model.first_sampling_observer = observer
    torch.cuda.reset_peak_memory_stats(device)
    try:
        for step in range(3):
            samples, targets = next(batches)
            samples = samples.to(device)
            targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                        for key, value in target.items()} for target in targets]
            require(tuple(samples.shape) == (2, 3, 800, 800), 'Preflight requires batch2 at 800x800')
            rates = audit_warmup(optimizer, warmup, step)
            optimizer.zero_grad(set_to_none=True)
            capture.clear()
            observer.clear()
            with torch.cuda.amp.autocast():
                output = model(samples, targets=targets)
            with torch.cuda.amp.autocast(enabled=False):
                losses = criterion(criterion_inputs(output), targets, epoch=0, step=step, global_step=step,
                                   epoch_step=len(loader))
            validate_losses(losses)
            audit = dict(audit_variant_output(model, capture.result, variant, observer),
                         **audit_training_output(output, capture.result))
            before = {name: value.detach().clone() for name, value in parameters.items()}
            loss = sum(losses.values())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gradients = head_gradient_report(parameters)
            global_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
            require(bool(torch.isfinite(global_norm)), 'Nonfinite global gradient norm')
            update = step_optimizer(optimizer, scaler, warmup)
            changes = parameter_changes(parameters, before)
            report['steps'].append(dict(step=step, input_shape=list(samples.shape), loss=float(loss.detach()),
                learning_rates=rates, head_gradients=gradients, head_parameter_max_changes=changes,
                gradient_norm_before_clip=float(global_norm), **update, **audit))
            capture.clear()
            observer.clear()
            del output, losses, loss, before
        torch.cuda.synchronize(device)
        report.update(training_input_shape=[2, 3, 800, 800], optimizer_updates=len(report['steps']),
                      peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 1024**2,
                      peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 1024**2)
        report['final_head_parameter_max_changes'] = parameter_changes(
            parameters, initial_parameters, require_weight_update=True)
    finally:
        handle.remove()
        capture.clear()
        observer.clear()
        if variant == 'sampling':
            model.first_sampling_observer = None
    report['no_gt_inference'] = audit_inference(model, samples)
    report['passed'] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--initialization', type=Path, required=True)
    parser.add_argument('--variant', choices=('sampling', 'v256'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = dict(passed=False, config=str(args.config.resolve()),
                  initialization_path=str(args.initialization.resolve()), variant=args.variant)
    try:
        run(args.config, args.initialization, args.variant, report)
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
