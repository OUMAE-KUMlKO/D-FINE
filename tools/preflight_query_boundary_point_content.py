#!/usr/bin/env python3
"""Verify a zero-output point-content branch and two disposable AMP/DDP updates."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
POINT_PREFIX = 'boundary_content.point_head.'


def restore_retained_weights(model, weights):
    current = model.state_dict()
    added = {key for key in current if key.startswith(POINT_PREFIX)}
    if not added or set(weights) != set(current)-added:
        raise ValueError('Only newly added point_head tensors may be absent from the retained EMA')
    merged = dict(current)
    merged.update(weights)
    model.load_state_dict(merged, strict=True)
    restored = model.state_dict()
    if any(not torch.equal(value.detach().cpu(), restored[key].detach().cpu())
           for key, value in weights.items()):
        raise ValueError('Retained model tensors were not restored exactly')
    return sorted(added)


def set_probe_training_mode(model):
    model.requires_grad_(False)
    model.boundary_content.point_head.requires_grad_(True)
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm): module.eval()


def gradient_norm(parameters):
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not gradients or not all(bool(torch.isfinite(gradient).all()) for gradient in gradients):
        raise RuntimeError('Missing or nonfinite point-head gradients')
    return float(sum(gradient.detach().float().square().sum() for gradient in gradients).sqrt())


def final_localization_gradient(losses, output_projection, scale):
    gradient, = torch.autograd.grad((losses['loss_bbox']+losses['loss_giou'])*scale,
                                     output_projection, retain_graph=True)
    gradient = gradient.detach().float()/scale
    if not bool(torch.isfinite(gradient).all()):
        raise RuntimeError('Nonfinite final-localization gradient')
    return float(gradient.norm())


def run(args):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate
    from tools.query_boundary_point_content import install_boundary_point_content
    from tools.train_boundary_query import guard_raw_losses, write_json
    from tools.train_query_full80 import criterion_fp32_inputs, validate_protocol

    dist_utils.setup_distributed(seed=0)
    output, failed = Path(args.output_dir), False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Point-content preflight requires one complete eight-GPU node')
        if dist_utils.is_main_process(): output.mkdir(parents=True, exist_ok=False)
        torch.distributed.barrier()
        cfg = YAMLConfig(args.config)
        validate_protocol(cfg, 'sampling')
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            raw = cfg.model
            bridge = install_boundary_point_content(raw)
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        weights, expected = checkpoint['ema']['module'], checkpoint['metrics']['coco_eval_bbox']
        if checkpoint.get('epoch') != 87 or len(weights) != 1284 or len(expected) != 12:
            raise ValueError('Expected the retained single-layer epoch88 best EMA')
        added = restore_retained_weights(raw, weights)
        del weights, checkpoint
        if bool(bridge.point_head.content_out.count_nonzero()):
            raise ValueError('New point-content output projection must start at exactly zero')
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', dist_utils.get_rank())))
        raw.float().to(device).eval().requires_grad_(False)
        criterion = cfg.criterion.to(device).eval()
        criterion.register_forward_pre_hook(criterion_fp32_inputs, with_kwargs=True)
        guard_raw_losses(getattr(criterion, 'base_criterion', criterion))
        postprocessor = cfg.postprocessor.to(device).eval()
        val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(val_loader.dataset) != 548: raise ValueError('Expected all548 validation images')
        first_images, _ = next(iter(val_loader))
        first_images = first_images.to(device)
        with torch.no_grad():
            on = raw(first_images)
            # The bridge has released transient features before EMA deepcopy.
            ema = copy.deepcopy(raw).eval().requires_grad_(False)
            if (ema.boundary_content is bridge or ema.boundary_content.point_head is bridge.point_head
                    or next(ema.boundary_content.point_head.parameters()).data_ptr()
                    == next(bridge.point_head.parameters()).data_ptr()):
                raise RuntimeError('EMA point bridge/head must be independent')
            bridge.point_enabled = False
            if not ema.boundary_content.point_enabled:
                raise RuntimeError('Raw point-enable flag leaked into EMA')
            off = raw(first_images)
            bridge.point_enabled = True
            ema_predictions = ema(first_images)
            identity = {key: bool(torch.equal(on[key], off[key])) for key in ('pred_boxes', 'pred_logits')}
            ema_identity = {key: bool(torch.equal(on[key], ema_predictions[key])) for key in identity}
            if not all(identity.values()) or not all(ema_identity.values()):
                raise RuntimeError('Zero-output point branch or independent EMA changed initial predictions')
            del on, off, ema_predictions, ema, first_images
            metrics, _ = evaluate(raw, criterion, postprocessor, val_loader, cfg.evaluator,
                                  device, epoch=87, use_wandb=False)
        actual = metrics['coco_eval_bbox']
        if len(actual) != 12: raise ValueError('Expected twelve initial detection metrics')
        deviation = max(abs(a-b) for a, b in zip(actual, expected))
        if deviation > 1e-8: raise RuntimeError(f'Initial retained EMA reproduction failed: {deviation}')
        if dist_utils.is_main_process():
            write_json(output/'initial_validation.json', dict(passed=True, metrics=actual,
                expected_metrics=expected, max_reproduction_deviation=deviation,
                initial_point_onoff_exact=identity, independent_ema_predictions_exact=ema_identity,
                interpretation='Zero-output branch baseline reproduction, not an accuracy improvement'))

        dist_utils.setup_seed(0)
        set_probe_training_mode(raw)
        head = raw.boundary_content.point_head
        model = dist_utils.warp_model(raw, sync_bn=False, find_unused_parameters=True)
        criterion.train()
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4,
            betas=tuple(cfg.yaml_cfg['optimizer']['betas']), weight_decay=cfg.yaml_cfg['optimizer']['weight_decay'])
        scaler = cfg.scaler
        if scaler.get_scale() != 256. or optimizer.state:
            raise RuntimeError('Expected a fresh AMP scaler and point-head optimizer')
        updates = []
        optimizer.register_step_post_hook(lambda *_args: updates.append(1))
        loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
        if len(loader) != 404 or len(loader.dataset) != 6471:
            raise ValueError('Expected the original training split and batch size')
        loader.generator = torch.Generator().manual_seed(dist_utils.get_rank())
        loader.set_epoch(88)
        loader.sampler.set_epoch(88)
        bn_state = [(module, {name: value.detach().clone() for name, value in module.named_buffers(recurse=False)})
                    for module in raw.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm)]
        initial_output = head.content_out.detach().clone()
        records, iterator = [], iter(loader)
        for step in range(2):
            images, targets = next(iterator)
            images = images.to(device)
            if images.shape[0] != 2 or tuple(images.shape[-2:]) != (640, 640):
                raise ValueError('Expected two real640 training images per GPU')
            targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                        for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda'):
                predictions = model(images, targets=targets)
            stats = {key: float(value) if isinstance(value, torch.Tensor) else value
                     for key, value in bridge.last_stats.items()}
            if (not stats.get('dn_exact', False) or stats.get('dn_queries', 0) <= 0
                    or stats.get('native_grid_sample_calls') != 3):
                raise RuntimeError('Expected unchanged DN prefix and exactly three native sampling calls')
            with torch.autocast(device_type='cuda', enabled=False):
                losses = criterion(predictions, targets, epoch=88, step=step,
                                   global_step=88*404+step, epoch_step=404)
            if not any('aux' in key for key in losses) or not any('dn' in key for key in losses):
                raise RuntimeError('Original auxiliary and DN supervision must both be present')
            localization_norm = final_localization_gradient(losses, head.content_out, scaler.get_scale())
            if localization_norm <= 0: raise RuntimeError('Point output received no final localization gradient')
            scaler.scale(sum(losses.values())).backward()
            if any(parameter.grad is None for parameter in head.parameters()):
                raise RuntimeError('A point-head parameter is disconnected from the full criterion')
            gradients = torch.cat([parameter.grad.detach().flatten() for parameter in head.parameters()])
            synchronized = gradients.clone()
            torch.distributed.all_reduce(synchronized)
            synchronized /= dist_utils.get_world_size()
            torch.testing.assert_close(gradients, synchronized, atol=1e-7, rtol=1e-5)
            scaler.unscale_(optimizer)
            output_norm = gradient_norm([head.content_out])
            input_norm = gradient_norm([head.content_in])
            condition_norm = gradient_norm(list(head.query_condition.parameters())+
                list(head.evidence_condition.parameters())+list(head.condition.parameters()))
            if output_norm <= 0 or (step == 1 and (input_norm <= 0 or condition_norm <= 0)):
                raise RuntimeError('Expected output gradients immediately and input/condition gradients on step2')
            if any(parameter.grad is not None for name, parameter in raw.named_parameters()
                   if not name.startswith(POINT_PREFIX)):
                raise RuntimeError('Retained detector parameters must stay frozen')
            torch.nn.utils.clip_grad_norm_(head.parameters(), cfg.clip_max_norm)
            scaler.step(optimizer)
            scaler.update()
            if len(updates) != step+1: raise RuntimeError('A disposable preflight update was skipped')
            records.append(dict(step=step+1, final_localization_output_gradient_norm=localization_norm,
                output_gradient_norm=output_norm, input_gradient_norm=input_norm,
                condition_gradient_norm=condition_norm, synchronized_gradients=True,
                criterion_losses=sorted(losses), forward=stats, scaler_scale=scaler.get_scale()))
            del predictions, losses, images, targets, gradients, synchronized
        for module, before in bn_state:
            if module.training or any(not torch.equal(before[key], value) for key, value in module.named_buffers(recurse=False)):
                raise RuntimeError('Frozen BatchNorm state changed')
        output_change = float((head.content_out.detach()-initial_output).abs().max())
        if output_change <= 0: raise RuntimeError('Point output projection did not update')
        report = dict(passed=True, rank=dist_utils.get_rank(), initial_metrics=actual,
            max_reproduction_deviation=deviation, initial_point_onoff_exact=identity,
            independent_ema_predictions_exact=ema_identity, added_state_keys=added,
            new_head_parameters=sum(parameter.numel() for parameter in head.parameters()),
            steps=records, successful_updates=2, skipped_updates=0,
            retained_parameters_frozen=True, batchnorm_frozen=True,
            point_output_max_abs_change=output_change, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            transient_weights_discarded=True, training_checkpoint_saved=False,
            training_resolution=640, data_epoch=88,
            interpretation='Integration and gradient checks only; two updates do not measure AP potential')
        write_json(output/f'preflight_rank{dist_utils.get_rank()}.json', report)
        ranks = dist_utils.all_gather(report)
        if dist_utils.is_main_process():
            write_json(output/'preflight.json', dict(passed=True, checkpoint=args.checkpoint,
                initialization_component='ema', source_epoch=87, ranks=ranks,
                initial_validation='Zero-output retained-model reproduction, not an improvement result',
                diagnostic_training_steps=2, only_point_head_trained=True,
                learning_rate=1e-4, full_original_criterion=True, weights_discarded=True))
        del iterator
    except BaseException as error:
        failed = True
        output.mkdir(parents=True, exist_ok=True)
        write_json(output/f'failure_rank{dist_utils.get_rank()}.json', dict(error=repr(error)))
        raise
    finally:
        if failed and torch.distributed.is_initialized(): torch.distributed.destroy_process_group()
        else: dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    run(parser.parse_args())
