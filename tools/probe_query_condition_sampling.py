#!/usr/bin/env python3
"""Discard three AMP query-condition updates after identity and gradient audits."""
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
from tools.probe_query_attention import scaled_localization_gradients
from tools.train_boundary_query import criterion_inputs, guard_raw_losses

MODES = ('normal', 'off', 'shuffle')


class ConditionObserver:
    def __init__(self, detached=False):
        self.detached = detached
        self.clear()

    def clear(self):
        self.events, self.layers, self.condition = {}, {}, None

    def copy(self, payload):
        return {k: v.detach().cpu().clone() if self.detached and isinstance(v, torch.Tensor) else v
                for k, v in payload.items()}

    def __call__(self, event, payload):
        if event == 'layer_boxes':
            index = int(payload['layer_index'])
            require(index not in self.layers, 'Duplicate layer observation')
            self.layers[index] = self.copy(payload)
        elif event in ('sampling_input', 'first_attention', 'pre_boxes'):
            require(event not in self.events, f'Duplicate {event} observation')
            self.events[event] = self.copy(payload)

    def observe_condition(self, payload):
        require(self.condition is None, 'Duplicate condition observation')
        self.condition = self.copy(payload)


def audit_condition(payload, content):
    original, condition, gate = [payload[k] for k in ('original_query', 'condition_query', 'gate')]
    require(not original.requires_grad and not condition.requires_grad, 'Condition query must be detached')
    require(torch.equal(original, content), 'Condition must use the original encoder query')
    require(gate.shape == (*content.shape[:2], 32), 'Expected one 32-channel gate per query')
    require(bool(torch.isfinite(gate).all()) and bool(((gate >= 0) & (gate <= 2)).all()),
            'Gate must be finite and bounded in [0,2]')
    mode = payload['mode']
    require(mode in MODES, 'Unknown condition mode')
    if mode == 'shuffle':
        permutation = payload['permutation']
        require(isinstance(permutation, torch.Tensor), 'Shuffle must expose its permutation')
        if permutation.ndim == 1:
            permutation = permutation[None].expand(original.shape[0], -1)
        expected = torch.arange(original.shape[1], device=permutation.device)[None].expand_as(permutation)
        require(permutation.shape == original.shape[:2], 'Shuffle permutation shape differs')
        require(torch.equal(permutation.sort(-1).values, expected), 'Shuffle is not a query permutation')
        require(bool((permutation != expected).all()), 'Shuffle must have no self-pairs')
        require(torch.equal(condition, original.gather(1, permutation[..., None].expand_as(original))),
                'Shuffle must stay within each image')
    else:
        require(torch.equal(original, condition), 'Normal/OFF changed the source query')
    if mode == 'off':
        require(torch.equal(gate, torch.ones_like(gate)), 'OFF must use a unit gate')
    return dict(mode=mode, encoder_query_exact=True, query_detached=True,
                gate_min=float(gate.detach().min()), gate_max=float(gate.detach().max()),
                gate_nonunit=bool((gate.detach() != 1).any()),
                shuffle_no_self_pairs=mode == 'shuffle')


def localization_gradient_report(losses, weight, scaler):
    groups = dict(pre_boxes=('loss_bbox_pre', 'loss_giou_pre'),
                  first_g5=('loss_bbox_aux_0', 'loss_giou_aux_0'), final=('loss_bbox', 'loss_giou'))
    report = {}
    for name, keys in groups.items():
        gradient, method = scaled_localization_gradients(sum(losses[k] for k in keys), {'weight': weight}, scaler)
        value = gradient['weight']
        require(value is not None and bool(torch.isfinite(value).all()), f'Missing/nonfinite {name} gradient')
        norm = float(value.detach().float().norm())
        require(math.isfinite(norm) and norm > 0, f'Zero {name} localization gradient')
        report[name] = dict(loss_keys=keys, norm=norm, diagnostic=method)
    return report


@torch.no_grad()
def check_initial_identity(model, samples):
    head = model.first_sampling_head
    previous = (model.first_sampling_enabled, model.first_sampling_observer,
                head.condition_mode, head.condition_observer)
    training = [(module, module.training) for module in model.modules()]
    flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    results = []
    try:
        model.eval().requires_grad_(False)
        model.first_sampling_enabled = True
        for mode in MODES:
            observer = ConditionObserver(detached=True)
            head.condition_mode, head.condition_observer = mode, observer.observe_condition
            model.first_sampling_observer = observer
            output = model(samples)
            audit_condition(observer.condition, observer.events['sampling_input']['content'])
            require(torch.equal(observer.condition['gate'], torch.ones_like(observer.condition['gate'])),
                    'Zero initialization must give exactly unit gates')
            results.append((observer, {k: output[k].detach().cpu().clone() for k in ('pred_boxes', 'pred_logits')}))
        reference = results[0]
        for other in results[1:]:
            for event, keys in (
                ('sampling_input', ('evidence', 'content', 'boxes_unact', 'selected_indices', 'delta_pixels')),
                ('first_attention', ('original_locations', 'locations', 'attention_weights', 'output')),
                ('pre_boxes', ('boxes',))):
                for key in keys:
                    require(torch.equal(reference[0].events[event][key], other[0].events[event][key]),
                            f'Zero condition changed {event}.{key}')
            require(set(reference[0].layers) == set(other[0].layers) == set(range(6)), 'Expected all six layers')
            for index in range(6):
                require(torch.equal(reference[0].layers[index]['boxes'], other[0].layers[index]['boxes']),
                        f'Zero condition changed layer {index}')
            for key in reference[1]:
                require(torch.equal(reference[1][key], other[1][key]), f'Zero condition changed final {key}')
        return dict(passed=True, modes=list(MODES), all_six_layers_exact=True, final_predictions_exact=True,
                    selection_content_coarse_evidence_exact=True, first_sampling_preserved=True,
                    input_shape=list(samples.shape))
    finally:
        model.first_sampling_enabled, model.first_sampling_observer, head.condition_mode, head.condition_observer = previous
        for parameter, flag in flags:
            parameter.requires_grad_(flag)
        for module, flag in training:
            module.training = flag


def run(config, checkpoint, report):
    from src.misc import dist_utils
    from tools.train_query_condition_sampling import build_model, set_head_training_mode, snapshot_base, assert_base_unchanged

    require(int(os.environ.get('WORLD_SIZE', 1)) == 1, 'Preflight requires one GPU process')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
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
                  trained_weights_saved=False, training_input_shape=list(samples.shape),
                  amp_initial_scale=256, bn_policy='eval', head_lr=1e-4)
    report['initial_identity'] = check_initial_identity(model, samples.to(device))
    set_head_training_mode(model)
    criterion = cfg.criterion.to(device).train()
    guard_raw_losses(criterion)
    head = model.first_sampling_head
    weight = head.query_projection.weight
    require([n for n, p in model.named_parameters() if p.requires_grad] == ['first_sampling_head.query_projection.weight'],
            'Only query projection may be trainable')
    require(tuple(weight.shape) == (32, 256) and weight.numel() == 8192, 'Expected exactly 8192 new weights')
    optimizer = torch.optim.AdamW([weight], lr=1e-4, weight_decay=1.25e-4, betas=(.9, .999))
    scaler = torch.cuda.amp.GradScaler(init_scale=256, growth_interval=2000)
    capture, observer = FrontendCapture(), ConditionObserver()
    handle = model.frontend.register_forward_hook(capture)
    previous = (model.first_sampling_observer, head.condition_observer, head.condition_mode)
    model.first_sampling_observer, head.condition_observer = observer, observer.observe_condition
    head.condition_mode = 'normal'
    torch.cuda.reset_peak_memory_stats(device)
    try:
        for step in range(3):
            if step:
                samples, targets = next(iterator)
            samples = samples.to(device)
            targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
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
            require(not inputs['evidence'].requires_grad and not inputs['content'].requires_grad,
                    'Frozen C evidence and query must stay detached')
            condition = audit_condition(observer.condition, inputs['content'])
            if step:
                require(condition['gate_nonunit'], 'Updated condition must produce nonunit gates')
            sampling = audit_sampling_observation(inputs, attention)
            require(sampling['dn_queries'] > 0, 'Preflight must include original DN slots')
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
            require(math.isfinite(change) and change > 0, 'Query projection did not update')
            assert_base_unchanged(model, frozen)
            report['steps'].append(dict(step=step, loss=float(total.detach()), optimizer_updated=True,
                localization=gradients, total_gradient_norm=norm, parameter_max_change=change,
                amp_scale=scaler.get_scale(), sampling=sampling, condition=condition, frozen_state_unchanged=True, **audit))
            capture.clear(); observer.clear()
            del output, losses, total, inputs, attention, before
        report.update(passed=True, frozen_state_unchanged=True, actual_optimizer_updates=3,
                      peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 1024**2)
    finally:
        model.first_sampling_observer, head.condition_observer, head.condition_mode = previous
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
