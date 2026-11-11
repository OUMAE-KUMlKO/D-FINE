#!/usr/bin/env python3
"""Check the paired G5 initializer and three real-image training steps before DDP."""

import argparse
import gc
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def gradient_norm(parameter, name):
    gradient = parameter.grad
    require(gradient is not None, f'{name} has no gradient')
    require(bool(torch.isfinite(gradient).all()), f'{name} has nonfinite gradients')
    return float(gradient.float().norm())


def compare_predictions(actual, expected):
    differences = {}
    for key in ('pred_logits', 'pred_boxes'):
        require(actual[key].shape[1] == 300, f'{key} must retain 300 ordinary queries')
        differences[key] = float((actual[key] - expected[key]).abs().max())
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-4, atol=1e-4)
    return differences


def run(args, report):
    from src.core import YAMLConfig
    from train_boundary_query import (
        criterion_inputs, guard_raw_losses, load_g5_checkpoint, optimizer_groups,
    )

    device = torch.device(args.device)
    if device.type == 'cuda':
        if device.index is None:
            device = torch.device('cuda', 0)
        torch.cuda.set_device(device)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False

    cfg = YAMLConfig(args.config, train_dataloader={
        'total_batch_size': 4, 'num_workers': 0, 'shuffle': False, 'drop_last': True,
    })
    model = cfg.model
    require(hasattr(model, 'frontend'), 'The experimental config must construct a query frontend')
    report['checkpoint_load'] = load_g5_checkpoint(model, args.checkpoint)
    model.to(device).eval()
    loader = cfg.train_dataloader
    loader.set_epoch(0)
    samples, targets = next(iter(loader))
    require(samples.shape[0] == 4, 'Preflight requires the first four real training images')
    samples = samples.to(device)
    targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in target.items()} for target in targets]
    report['batch_shape'] = list(samples.shape)
    report['gt_counts'] = [int(len(target['labels'])) for target in targets]
    report['image_ids'] = [int(target['image_id'].item()) for target in targets]

    control_cfg = YAMLConfig(args.control_config)
    control = control_cfg.model
    require(not hasattr(control, 'frontend'), 'Control config must construct the original full G5')
    report['control_checkpoint_load'] = load_g5_checkpoint(control, args.checkpoint)
    control.to(device).eval()
    image = F.interpolate(samples[:1], size=(640, 640), mode='bilinear', align_corners=False)
    with torch.no_grad():
        expected = control(image)
        actual = model(image)
        report['initial_max_absolute_error'] = compare_predictions(actual, expected)
        with_targets = model(image, targets=targets[:1])
        changed = dict(targets[0])
        changed['boxes'] = torch.zeros_like(changed['boxes'])
        changed['labels'] = (changed['labels'] + 1) % model.decoder.num_classes
        with_changed_targets = model(image, targets=[changed])
        report['eval_targets_max_absolute_error'] = {
            'provided': compare_predictions(with_targets, actual),
            'changed': compare_predictions(with_changed_targets, actual),
        }
    report['initialization_passed'] = True
    del expected, actual, with_targets, with_changed_targets, changed, image, control, control_cfg
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    if args.init_only:
        report.update(pass_=True, training_validated=False, scope='initialization_only')
        return

    criterion = cfg.criterion.to(device)
    require(hasattr(criterion, 'base_criterion'), 'Expected the boundary-query criterion wrapper')
    base_criterion = criterion.base_criterion
    require(base_criterion.weight_dict.get('loss_ddf') == 0, 'Native DDF weight must be exactly zero')
    guard_raw_losses(base_criterion)
    criterion.train()
    model.train()
    optimizer = torch.optim.AdamW(optimizer_groups(model), betas=(0.9, 0.999))
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == 'cuda', init_scale=1024)
    head_names = ('delta_content_head', 'delta_box_head', 'exists_head',
                  'representative_head', 'relation_head')
    report['steps'] = []
    relation_verified = False
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=device.type == 'cuda'):
            outputs = model(samples, targets=targets)
        require(outputs['pred_boxes'].shape[:2] == (4, 300), 'Ordinary output must be [4,300,4]')
        require(outputs['pred_logits'].shape[:2] == (4, 300), 'Ordinary logits must retain 300 queries')
        enc_aux = outputs['enc_aux_outputs']
        require(len(enc_aux) == 1, 'Expected one original encoder auxiliary output')
        require(enc_aux[0]['pred_boxes'].shape[:2] == (4, 300), 'Encoder boxes must retain 300 slots')
        require(enc_aux[0]['pred_logits'].shape[:2] == (4, 300), 'Encoder logits must retain 300 slots')
        dn_count, ordinary_count = outputs['dn_meta']['dn_num_split']
        require(int(dn_count) > 0 and int(ordinary_count) == 300, 'DN must precede the 300 ordinary queries')
        pool = outputs['query_aux_outputs']
        exists = pool['exists_logits']
        require(exists.requires_grad, 'Pool existence logits must remain attached to autograd')
        exists.retain_grad()
        outside = ~torch.zeros_like(exists, dtype=torch.bool).scatter_(1, pool['selected_local'], True)
        require(bool(outside.any()), 'The preflight pool must contain unselected candidates')
        with torch.cuda.amp.autocast(enabled=False):
            loss_inputs = criterion_inputs(outputs)
            losses = criterion(loss_inputs, targets, epoch=0, step=step, global_step=step)
            require(bool(losses), 'Criterion returned no losses')
            for key, value in losses.items():
                require(bool(torch.isfinite(value).all()), f'Nonfinite loss: {key}')
                if key.startswith('loss_ddf'):
                    require(bool((value == 0).all()), f'DDF contributed nonzero loss: {key}')
            loss = sum(losses.values())
            require(bool(torch.isfinite(loss)), 'Nonfinite total loss')
        scale_before = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        require(exists.grad is not None, 'Pool existence logits received no gradient')
        outside_gradient = exists.grad.detach().float()[outside] / scale_before
        require(bool(torch.isfinite(outside_gradient).all()), 'Unselected existence gradients are nonfinite')
        outside_nonzero = int(torch.count_nonzero(outside_gradient))
        require(outside_nonzero > 0, 'Unselected pool candidates received no existence supervision')
        gradients = {}
        for name in head_names:
            parameter = getattr(model.frontend, name)[-1].weight
            norm = (0.0 if name == 'relation_head' and parameter.grad is None
                    else gradient_norm(parameter, name))
            gradients[name] = norm
            if name == 'relation_head':
                relation_verified |= norm > 0
            else:
                require(norm > 0, f'{name} final weight received zero gradient at step {step}')
        projection = model.frontend.projection.weight
        gradients['projection'] = gradient_norm(projection, 'projection') if projection.grad is not None else 0.0
        if step > 0:
            require(gradients['projection'] > 0, f'Boundary projection received no gradient after warm start, step {step}')
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        require(bool(torch.isfinite(total_norm)), 'Nonfinite global gradient norm')
        scaler.step(optimizer)
        scaler.update()
        scale_after = scaler.get_scale()
        updated = scale_after >= scale_before
        require(updated, f'GradScaler skipped optimizer step {step}')
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        row = {
            'step': step, 'loss': float(loss.detach()),
            'losses': {key: float(value.detach()) for key, value in losses.items()},
            'gradient_norms': gradients, 'unclipped_global_gradient_norm': float(total_norm),
            'unselected_existence_nonzero_gradients': outside_nonzero,
            'unselected_existence_gradient_norm': float(outside_gradient.norm()),
            'pool_size': int(exists.shape[1]), 'ordinary_queries': 300, 'enc_aux_queries': 300,
            'dn_queries': int(dn_count), 'optimizer_updated': updated,
            'scale_before': scale_before, 'scale_after': scale_after,
            'peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None,
        }
        report['steps'].append(row)
        write_report(args.output, report)
        print(f'preflight step={step + 1}/3 loss={row["loss"]:.6f} grad={gradients}', flush=True)
        del outputs, enc_aux, pool, exists, outside, outside_gradient, loss_inputs, losses, loss, total_norm

    require(relation_verified, 'This real batch did not verify any nonzero relation-head gradient in three steps')
    report.update(pass_=True, training_validated=True, scope='initialization_and_three_training_steps',
                  relation_gradient_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--control-config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--init-only', action='store_true', help='Only run initialization checks; useful for a CPU smoke check')
    args = parser.parse_args()
    report = {'pass': False, 'config': args.config, 'control_config': args.control_config,
              'checkpoint': args.checkpoint, 'device': args.device, 'seed': 0,
              'amp': torch.device(args.device).type == 'cuda', 'training_validated': False,
              'init_only': args.init_only}
    try:
        run(args, report)
        report['pass'] = report.pop('pass_', False)
    except Exception as error:
        report.pop('pass_', None)
        report['error'] = f'{type(error).__name__}: {error}'
        write_report(args.output, report)
        raise
    write_report(args.output, report)
    print(json.dumps({'pass': report['pass'], 'scope': report['scope'], 'output': args.output}), flush=True)


if __name__ == '__main__':
    main()
