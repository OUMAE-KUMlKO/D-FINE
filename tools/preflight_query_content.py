#!/usr/bin/env python3
"""Check C initialization and actual decoder gradients on real training images."""
import argparse
import gc
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def partition_losses(losses):
    parts = dict(classification=0., localization=0., encoder=0.)
    for name, value in losses.items():
        if '_dn' in name:
            continue
        if '_enc_' in name:
            parts['encoder'] += value
        elif name.startswith('loss_vfl'):
            parts['classification'] += value
        elif name.startswith(('loss_bbox', 'loss_giou', 'loss_fgl')):
            parts['localization'] += value
    return parts


def gradient_summary(names, gradients):
    report = {}
    for name, gradient in zip(names, gradients):
        if gradient is None:
            report[name] = None
        else:
            if not bool(torch.isfinite(gradient).all()):
                raise AssertionError(f'Nonfinite content gradient: {name}')
            report[name] = float(gradient.detach().float().norm())
    return report


def probe_loss_gradients(model, forward_losses):
    """Use one fresh graph and a releasing backward per isolated loss."""
    names, parameters = zip(*model.frontend.content_head.named_parameters())
    output_name = ('output_projection.weight' if hasattr(model.frontend.content_head, 'output_projection')
                   else '3.weight')
    report = {}
    for part in ('classification', 'localization', 'encoder'):
        model.zero_grad(set_to_none=True)
        print(f'Gradient probe: {part}', flush=True)
        losses = forward_losses()
        loss = partition_losses(losses)[part]
        loss.backward()
        report[part] = gradient_summary(names, [p.grad for p in parameters])
        if part == 'encoder':
            if any(p.grad is not None for p in parameters):
                raise AssertionError('Encoder pool loss trained the content head')
        else:
            if not report[part][output_name] > 0:
                raise AssertionError(f'{part} loss did not reach content output weight')
            if any(p.grad is not None for n, p in model.frontend.named_parameters()
                   if not n.startswith('content_head.')):
                raise AssertionError(f'{part} loss leaked into C scoring parameters')
        del loss, losses
    model.zero_grad(set_to_none=True)
    return report


def run(args, report):
    from src.core import YAMLConfig
    from tools.preflight_boundary_score import (
        FrontendCapture, audit_training_output, compare_predictions, require, validate_losses,
    )
    from tools.train_boundary_query import criterion_inputs, guard_raw_losses
    from tools.train_query_content import load_c_checkpoint, query_optimizer_groups

    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False

    def config(path, training=False):
        updates = {'train_dataloader': {'total_batch_size': 1, 'num_workers': 0,
                                       'shuffle': False, 'drop_last': True}} if training else {}
        cfg = YAMLConfig(path, **updates)
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        return cfg

    cfg = config(args.config, training=True)
    loader = cfg.train_dataloader
    loader.set_epoch(0)
    loader.collate_fn.scales = [640]
    samples, targets = next(iter(loader))
    samples = samples.to(device)
    targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()}
               for t in targets]
    image = F.interpolate(samples[:1], (640, 640), mode='bilinear', align_corners=False)
    report.update(batch_shape=list(samples.shape), gt_counts=[len(t['labels']) for t in targets],
                  image_ids=[int(t['image_id'].item()) for t in targets], models={}, steps=[])

    reference = None
    reference_init = None
    # Iterate paths, not cached YAMLConfig objects, so the previous model can die.
    for name, path in [('c_control', args.control_config), ('query_content', args.config)]:
        model_cfg = config(path) if name == 'c_control' else cfg
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = model_cfg.model
        loaded = load_c_checkpoint(model, args.checkpoint)
        model.to(device).eval()
        capture = FrontendCapture()
        handle = model.frontend.register_forward_hook(capture)
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            predictions = model(image)
            current_init = {key: capture.result[key].detach().cpu()
                            for key in ('content', 'boxes_unact', 'enc_logits', 'enc_boxes')}
            current_init.update({key: capture.result['pool'][key].detach().cpu()
                                 for key in ('ids', 'selected_local')})
            if reference is None:
                reference = {key: predictions[key].detach().cpu() for key in ('pred_boxes', 'pred_logits')}
                reference_init = current_init
                differences = {'pred_boxes': 0., 'pred_logits': 0.}
            else:
                differences = compare_predictions(predictions, reference)
                for key in current_init:
                    torch.testing.assert_close(current_init[key], reference_init[key], rtol=0, atol=0,
                                               msg=f'C initialization changed: {key}')
                require(model.frontend.content_enabled, 'Content residual must be enabled')
                expected_parameters = (30272 if model.frontend.content_query_conditioned else 21536)
                require(sum(p.numel() for p in model.frontend.content_head.parameters()) == expected_parameters,
                        'Unexpected content head dimensions')
            timings = []
            for _ in range(3):
                torch.cuda.synchronize()
                start = time.perf_counter()
                model(image)
                torch.cuda.synchronize()
                timings.append(1000 * (time.perf_counter() - start))
        report['models'][name] = dict(checkpoint_load=loaded, max_absolute_error=differences,
                                     inference_ms_median=float(np.median(timings)),
                                     peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                                     timing_mode='FP32, batch1, 640x640, warmup + 3 forwards')
        handle.remove()
        capture.clear()
        del predictions, current_init
        if name == 'c_control':
            del model, model_cfg
            gc.collect()
            torch.cuda.empty_cache()

    criterion = cfg.criterion.to(device)
    guard_raw_losses(criterion)
    optimizer = torch.optim.AdamW(query_optimizer_groups(model), betas=(.9, .999))
    scaler = torch.cuda.amp.GradScaler(init_scale=1024)
    capture = FrontendCapture()
    handle = model.frontend.register_forward_hook(capture)
    model.train()
    criterion.train()
    head = model.frontend.content_head
    conditioned = model.frontend.content_query_conditioned
    output_projection = head.output_projection if conditioned else head[-1]
    output_name = 'output_projection.weight' if conditioned else '3.weight'
    input_name = 'input_projection.weight' if conditioned else '1.weight'
    head_names, head_parameters = zip(*model.frontend.content_head.named_parameters())
    latest_audit = None

    def forward_losses(step=0):
        nonlocal latest_audit
        capture.clear()
        with torch.cuda.amp.autocast():
            outputs = model(samples, targets)
        with torch.cuda.amp.autocast(enabled=False):
            losses = criterion(criterion_inputs(outputs), targets, epoch=0, step=step, global_step=step)
        validate_losses(losses)
        latest_audit = audit_training_output(outputs, capture.result)
        require(capture.result['content'].requires_grad, 'Content residual was detached')
        require(not capture.result['boxes_unact'].requires_grad, 'Reference detach was removed')
        require(not capture.result['pool']['selected_evidence'].requires_grad,
                'Content evidence must be detached in this experiment')
        return losses

    try:
        torch.cuda.reset_peak_memory_stats()
        report['isolated_loss_gradients'] = probe_loss_gradients(model, forward_losses)
        report['decoder_to_c_scoring_gradient_absent'] = True
        report['gradient_probe_peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
        capture.clear()
        torch.cuda.reset_peak_memory_stats()
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            losses = forward_losses(step)
            audit = latest_audit
            loss = sum(losses.values())
            before = output_projection.weight.detach().clone()
            gate_before = head.query_gate.weight.detach().clone() if conditioned else None
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norms = gradient_summary(head_names, [p.grad for p in head_parameters])
            require(norms[output_name] > 0, 'Content output projection has no gradient')
            if step == 0:
                require(norms[input_name] == 0, 'Zero output projection should block the first input gradient')
            else:
                require(norms[input_name] > 0, 'Content input projection failed to open after updating output')
            if conditioned:
                require(norms['query_gate.weight'] == 0 if step == 0 else norms['query_gate.weight'] > 0,
                        'Query gate gradient did not follow the zero-output initialization path')
                if step == 2:
                    require(norms['query_norm.weight'] > 0, 'Query normalization gradient did not open')
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .1)
            require(bool(torch.isfinite(grad_norm)), 'Nonfinite global gradient norm')
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            require(scaler.get_scale() >= scale, 'AMP skipped a preflight optimizer update')
            delta = float((output_projection.weight.detach() - before).abs().max())
            require(delta > 0, 'Content output parameters did not change')
            gate_delta = (float((head.query_gate.weight.detach() - gate_before).abs().max())
                          if conditioned else None)
            if conditioned and step > 0:
                require(gate_delta > 0, 'Query gate parameters did not change')
            report['steps'].append(dict(step=step, loss=float(loss.detach()), gradients=norms,
                                        output_weight_max_change=delta, query_gate_weight_max_change=gate_delta,
                                        global_gradient_norm=float(grad_norm),
                                        amp_scale=scaler.get_scale(), **audit))
            capture.clear()
            del losses, loss, before
        report['update_peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
    finally:
        handle.remove()
    report['passed'] = True


def main():
    from tools.preflight_boundary_score import write_report
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--control-config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = {'passed': False, 'checkpoint': args.checkpoint}
    try:
        run(args, report)
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        write_report(args.output, report)


if __name__ == '__main__':
    main()
