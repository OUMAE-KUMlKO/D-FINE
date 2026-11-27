#!/usr/bin/env python3
"""Check zero-initialized C sampling identity and two real localization updates."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.preflight_boundary_score import FrontendCapture, audit_frontend, audit_training_output, require, validate_losses
from tools.probe_query_attention import C_CHECKPOINT, scaled_localization_gradients
from tools.train_boundary_query import criterion_inputs, guard_raw_losses
from tools.train_query_content import FIRST_SAMPLING_PREFIX, load_c_checkpoint, query_optimizer_groups, set_training_mode


def build_model(config, checkpoint):
    from src.core import YAMLConfig

    if str(Path(checkpoint).resolve()) != str(Path(C_CHECKPOINT).resolve()):
        raise ValueError('First sampling must initialize from archived C21385 EMA')
    cfg = YAMLConfig(str(config), train_dataloader=dict(total_batch_size=2, num_workers=0,
                                                      shuffle=False, drop_last=True))
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    options = cfg.yaml_cfg['DFINEBoundaryScore']
    if (options.get('first_sampling') is not True or options.get('first_sampling_max_pixels') != 2.
            or options.get('use_query_content', False) or options.get('content_attention', False)):
        raise ValueError('Expected first_sampling=True, max_pixels=2 and no content head')
    if cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0:
        raise ValueError('DDF must remain disabled')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = cfg.model
    loaded = load_c_checkpoint(model, checkpoint, new_prefix=FIRST_SAMPLING_PREFIX)
    if (loaded['source_epoch'] != 36 or loaded['initialized_new_keys'] != ['first_sampling_head.projection.weight']
            or model.frontend.content_head is not None or not model.first_sampling_enabled
            or model.first_sampling_head.max_pixels != 2.):
        raise ValueError('Unexpected source epoch, new keys or constructed sampling model')
    if bool(model.first_sampling_head.projection.weight.count_nonzero()):
        raise ValueError('New sampling projection must initialize at zero')
    loaded.update(checkpoint_component='ema.module', checkpoint=str(Path(checkpoint).resolve()),
                  new_parameter_count=model.first_sampling_head.projection.weight.numel())
    return cfg, model, loaded


def localization_groups(losses):
    groups = {'pre_boxes': ('loss_bbox_pre', 'loss_giou_pre'),
              'first_layer': ('loss_bbox_aux_0', 'loss_giou_aux_0')}
    return {name: (keys, sum(losses[key] for key in keys)) for name, keys in groups.items()}


def validate_sampling_gradients(gradients, step):
    norms = {}
    for name in ('weight', 'evidence'):
        value = gradients.get(name)
        require(value is not None and bool(torch.isfinite(value).all()),
                f'Missing/nonfinite sampling localization gradient: {name}')
        norm = float(value.detach().float().norm())
        if name == 'evidence' and step == 0:
            require(norm == 0., 'Initial zero sampling W must have zero evidence gradient')
        else:
            require(norm > 0., f'Sampling localization gradient must be nonzero: {name}, step {step}')
        norms[name] = norm
    return norms


def audit_sampling_observation(inputs, attention):
    delta = inputs['delta_pixels']
    original, locations = attention['original_locations'], attention['locations']
    dn = int(attention['num_denoising'])
    require(delta.shape == (original.shape[0], 300, 8, 3, 2), 'Unexpected sampling displacement shape')
    require(original.shape == locations.shape == (delta.shape[0], dn + 300, 8, 12, 2),
            'Unexpected first cross-attention location shape')
    require(bool(torch.isfinite(delta).all()) and bool((delta.abs() <= 2.).all()),
            'Sampling displacement exceeds the finite two-pixel bound')
    require(torch.equal(original[:, :dn], locations[:, :dn]), 'DN sampling positions changed')
    require(torch.equal(original[..., 3:, :], locations[..., 3:, :]), 'Non-stride8 sampling positions changed')
    height, width = inputs['input_size']
    expected = original[:, dn:, :, :3] + delta.float() / delta.new_tensor([width, height], dtype=torch.float32)
    torch.testing.assert_close(locations[:, dn:, :, :3], expected, rtol=0, atol=2e-7)
    return dict(dn_queries=dn, dn_unchanged=True, other_levels_unchanged=True,
                max_abs_delta_pixels=float(delta.detach().float().abs().max()))


class Observer:
    def __init__(self, detached=False):
        self.detached, self.events = detached, {}

    def __call__(self, event, payload):
        if event not in ('sampling_input', 'first_attention'):
            return
        require(event not in self.events, f'Duplicate first-sampling event: {event}')
        self.events[event] = ({key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
                               for key, value in payload.items()} if self.detached else payload)

    def clear(self):
        self.events.clear()


@torch.no_grad()
def check_initial_identity(model, samples):
    model.eval()
    results = []
    try:
        for enabled in (False, True):
            observer = Observer(detached=True)
            model.first_sampling_observer = observer
            model.first_sampling_enabled = enabled
            output = model(samples)
            results.append((observer.events, {key: output[key].detach().cpu().clone()
                                              for key in ('pred_logits', 'pred_boxes')}))
            del output
        off, on = results
        checked = []
        for event, keys in (('sampling_input', ('content', 'boxes_unact', 'selected_indices', 'delta_pixels')),
                            ('first_attention', ('original_locations', 'locations', 'attention_weights', 'output'))):
            for key in keys:
                require(torch.equal(off[0][event][key], on[0][event][key]), f'Initial ON/OFF changed {event}.{key}')
                checked.append(f'{event}.{key}')
        for key in off[1]:
            require(torch.equal(off[1][key], on[1][key]), f'Initial ON/OFF changed {key}')
            checked.append(key)
        require(not bool(on[0]['sampling_input']['delta_pixels'].count_nonzero()), 'Initial displacement is nonzero')
        audit_sampling_observation(on[0]['sampling_input'], on[0]['first_attention'])
        return dict(passed=True, input_shape=list(samples.shape), exact_equal_fields=checked)
    finally:
        model.first_sampling_enabled = True
        model.first_sampling_observer = None


def run(config, checkpoint, report):
    require(int(os.environ.get('WORLD_SIZE', 1)) == 1, 'Two-step preflight requires one GPU process')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    cfg, model, loaded = build_model(config, checkpoint)
    report.update(checkpoint_load=loaded, amp_initial_scale=256, bn_policy='eval',
                  first_sampling=True, first_sampling_max_pixels=2., steps=[], transient_state_discarded=True)
    loader = cfg.train_dataloader
    loader.set_epoch(0)
    loader.collate_fn.scales = [800]
    samples, targets = next(iter(loader))
    samples = samples.to(device)
    targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in target.items()} for target in targets]
    require(tuple(samples.shape) == (2, 3, 800, 800), 'Preflight requires batch2 at 800x800')
    model.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    # Evaluation uses the native 640-position cache; train mode constructs positions at 800.
    identity_samples = F.interpolate(samples, size=(640, 640), mode='bilinear', align_corners=False)
    report['initial_identity'] = check_initial_identity(model, identity_samples)
    del identity_samples
    report['training_input_shape'] = list(samples.shape)
    set_training_mode(model, frozen=True)
    criterion = cfg.criterion.to(device).train()
    guard_raw_losses(criterion)
    groups = query_optimizer_groups(model)
    weight = model.first_sampling_head.projection.weight
    require(any(group['lr'] == 1e-3 and any(p is weight for p in group['params']) for group in groups),
            'Sampling projection is missing from the active optimizer')
    optimizer = torch.optim.AdamW(groups, betas=(.9, .999))
    scaler = torch.cuda.amp.GradScaler(init_scale=256)
    capture, observer = FrontendCapture(), Observer()
    handle = model.frontend.register_forward_hook(capture)
    model.first_sampling_observer = observer
    try:
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            capture.clear()
            observer.clear()
            with torch.cuda.amp.autocast():
                output = model(samples, targets=targets)
            with torch.cuda.amp.autocast(enabled=False):
                losses = criterion(criterion_inputs(output), targets, epoch=0, step=step, global_step=step)
            validate_losses(losses)
            audit = dict(audit_frontend(capture.result), **audit_training_output(output, capture.result))
            inputs, attention = observer.events['sampling_input'], observer.events['first_attention']
            evidence = inputs['evidence']
            require(evidence.shape == (2, 300, 4, 3, 32) and evidence.requires_grad,
                    'Expected differentiable selected boundary evidence')
            require(not inputs['content'].requires_grad and not inputs['boxes_unact'].requires_grad,
                    'Original query and coarse references must remain detached')
            sampling_audit = audit_sampling_observation(inputs, attention)
            require(sampling_audit['dn_queries'] > 0, 'Training preflight must include DN slots')
            gradient_reports = {}
            for group, (keys, localization) in localization_groups(losses).items():
                gradients, method = scaled_localization_gradients(
                    localization, dict(weight=weight, evidence=evidence), scaler)
                gradient_reports[group] = dict(loss_keys=keys, gradients=validate_sampling_gradients(gradients, step),
                                               diagnostic=method)
            del localization, gradients
            before = weight.detach().clone()
            total_loss = sum(losses.values())
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            total_norm = float(weight.grad.float().norm()) if weight.grad is not None else 0.
            require(math.isfinite(total_norm) and total_norm > 0, 'Sampling total gradient is not finite/nonzero')
            global_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .1)
            require(bool(torch.isfinite(global_norm)), 'Nonfinite global gradient')
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            require(scaler.get_scale() >= scale_before, 'Preflight AMP skipped an update')
            change = float((weight.detach() - before).abs().max())
            require(change > 0 and math.isfinite(change), 'Sampling projection did not update')
            report['steps'].append(dict(step=step, loss=float(total_loss.detach()), optimizer_updated=True,
                localization=gradient_reports, total_gradient_norm=total_norm, parameter_max_change=change,
                amp_scale=scaler.get_scale(), sampling=sampling_audit, **audit))
            capture.clear()
            observer.clear()
            del output, losses, inputs, attention, evidence, before, total_loss
        report.update(passed=True, peak_allocated_mib=torch.cuda.max_memory_allocated(device)/1024**2)
    finally:
        model.first_sampling_observer = None
        handle.remove()
        capture.clear()
        observer.clear()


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
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
