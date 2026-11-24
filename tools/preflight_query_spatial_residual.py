#!/usr/bin/env python3
"""Check identical spatial starts and real decoder gradients for P_res(delta_h)."""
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


def validate_residual_gradients(parameter_gradient, input_gradient, step):
    from tools.preflight_boundary_score import require

    require(bool(torch.isfinite(parameter_gradient).all())
            and bool(parameter_gradient.abs().sum() > 0),
            'Localization loss did not produce a finite nonzero new-projection gradient')
    require(bool(torch.isfinite(input_gradient).all()), 'Nonfinite residual input gradient')
    if step:
        require(bool(input_gradient.abs().sum() > 0), 'Residual input path did not open')


def run(root, report):
    from src.core import YAMLConfig
    from tools.evaluate_query_content_ablation import load_trained_ema
    from tools.preflight_boundary_score import FrontendCapture, audit_training_output, require, validate_losses
    from tools.preflight_query_content import partition_losses
    from tools.train_boundary_query import criterion_inputs, guard_raw_losses
    from tools.train_query_content import pair_optimizer_groups, set_training_mode

    manifest = json.loads((root / 'manifest.json').read_text())
    source = Path(manifest['source'])
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    cfg = YAMLConfig(str(source / 'configs/control.yml'), train_dataloader={
        'total_batch_size': 2, 'num_workers': 0, 'shuffle': False, 'drop_last': True})
    cfg.yaml_cfg['DFINEBoundaryScore'].update(
        content_spatial_mode='centered', content_spatial_residual=False)
    loader = cfg.train_dataloader
    loader.set_epoch(0)
    loader.collate_fn.scales = [800]
    samples, targets = next(iter(loader))
    samples = samples.to(device)
    targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in target.items()}
               for target in targets]
    require(tuple(samples.shape) == (2, 3, 800, 800), 'Expected two maximum-scale images')
    image = F.interpolate(samples[:1], (640, 640), mode='bilinear', align_corners=False)
    report.update(batch_shape=list(samples.shape), models={}, steps={}, transient_state_discarded=True)
    reference = None
    groups = [('control', source / 'configs/control.yml', manifest['checkpoint']),
              ('residual', source / 'configs/residual.yml', manifest['residual_checkpoint'])]
    for name, config, checkpoint in groups:
        residual_enabled = name == 'residual'
        model_cfg = YAMLConfig(str(config))
        model_cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        # Registry defaults can retain options from a previously created config.
        model_cfg.yaml_cfg['DFINEBoundaryScore'].update(
            content_spatial_mode='centered', content_spatial_residual=residual_enabled)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            model = model_cfg.model
        loaded = load_trained_ema(model, checkpoint)
        model.to(device).eval()
        head = model.frontend.content_head
        projection = getattr(head, 'spatial_residual_projection', None)
        capture = FrontendCapture()
        handle = model.frontend.register_forward_hook(capture)
        residual_handle = None
        residual_inputs = {}
        try:
            require(head.spatial_projection is not None, 'Trained spatial projection is missing')
            source_nonzero = int(head.spatial_projection.weight.count_nonzero())
            require(source_nonzero > 0, 'Source spatial projection must retain trained nonzero weights')
            require((projection is not None) == residual_enabled, 'Residual configuration was not applied')
            if residual_enabled:
                require(tuple(projection.weight.shape) == (256, 32) and projection.bias is None,
                        'Residual projection must be bias-free 32 to 256')
                require(not projection.weight.count_nonzero(), 'New residual projection must start at zero')
            with torch.no_grad():
                output = model(image)
                front = capture.result
                current = {k: output[k].detach().cpu().clone() for k in ('pred_boxes', 'pred_logits')}
                current.update({k: front[k].detach().cpu().clone()
                                for k in ('content', 'boxes_unact', 'enc_logits', 'enc_boxes')})
                current.update({k: front['pool'][k].detach().cpu().clone()
                                for k in ('ids', 'selected_local')})
                if reference is None:
                    reference = current
                for key, value in current.items():
                    torch.testing.assert_close(value, reference[key], rtol=0, atol=0,
                                               msg=f'Residual initialization changed: {key}')
                report['models'][name] = dict(checkpoint_load=loaded, initial_all_tensors_equal=True,
                    parameter_count=sum(p.numel() for p in model.parameters()),
                    source_spatial_nonzero_weights=source_nonzero,
                    content_spatial_mode='centered', content_spatial_residual=residual_enabled)
            capture.clear()
            del output, front, current
            if not residual_enabled:
                continue

            parameter = projection.weight
            require(not model.frontend.detach_content_evidence, 'Evidence must remain differentiable')
            criterion = model_cfg.criterion.to(device).train()
            guard_raw_losses(criterion)
            set_training_mode(model, frozen=True)  # BN eval; native parameters remain trainable.
            optimizer_groups = pair_optimizer_groups(model, 'trainable')
            parameter_groups = [group for group in optimizer_groups
                                for item in group['params'] if item is parameter]
            require(len(parameter_groups) == 1 and parameter_groups[0]['lr'] > 0,
                    'Residual projection must appear once in an active optimizer group')
            optimizer = torch.optim.AdamW(optimizer_groups, betas=(.9, .999))
            scaler = torch.cuda.amp.GradScaler(init_scale=256)

            def capture_residual_input(_module, inputs):
                residual_inputs['delta_h'] = inputs[0]

            residual_handle = projection.register_forward_pre_hook(capture_residual_input)
            torch.manual_seed(0)
            report['steps'][name] = []
            report['models'][name].update(residual_projection_initially_zero=True,
                                         residual_projection_in_optimizer=True, bn_policy='eval_both')
            torch.cuda.reset_peak_memory_stats(device)
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                capture.clear()
                residual_inputs.clear()
                with torch.cuda.amp.autocast():
                    output = model(samples, targets=targets)
                with torch.cuda.amp.autocast(enabled=False):
                    losses = criterion(criterion_inputs(output), targets, epoch=0, step=step, global_step=step)
                validate_losses(losses)
                audit = audit_training_output(output, capture.result)
                pool = capture.result['pool']
                require(pool['selected_evidence'].requires_grad, 'Selected evidence was detached')
                require(pool['content_spatial_evidence'].requires_grad, 'Spatial evidence was detached')
                require(capture.result['content'].requires_grad, 'Content residual was detached')
                require(not capture.result['boxes_unact'].requires_grad, 'Reference detach changed')
                require('delta_h' in residual_inputs, 'Residual projection was not called')
                delta_h = residual_inputs['delta_h']
                require(delta_h.requires_grad, 'Residual input was detached')
                localization = partition_losses(losses)['localization']
                loc_gradient, input_gradient = torch.autograd.grad(
                    localization, (parameter, delta_h), retain_graph=True)
                validate_residual_gradients(loc_gradient, input_gradient, step)
                loss = sum(losses.values())
                before = parameter.detach().clone()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                require(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
                        and bool(parameter.grad.abs().sum() > 0), 'Invalid total new-projection gradient')
                total_gradient_norm = float(parameter.grad.float().norm())
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .1)
                require(bool(torch.isfinite(norm)), 'Nonfinite gradient norm')
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                require(scaler.get_scale() >= old_scale, 'AMP skipped preflight update')
                change = float((parameter.detach() - before).abs().max())
                require(change > 0, 'New residual projection did not update')
                report['steps'][name].append(dict(step=step, loss=float(loss.detach()),
                    localization_gradient_norm=float(loc_gradient.float().norm()),
                    residual_input_gradient_norm=float(input_gradient.float().norm()),
                    projection_total_gradient_norm=total_gradient_norm,
                    projection_max_change=change, global_gradient_norm=float(norm),
                    selected_evidence_requires_grad=True, references_detached=True,
                    amp_scale=scaler.get_scale(), optimizer_updated=True, **audit))
                capture.clear()
                residual_inputs.clear()
                del output, losses, loss, localization, loc_gradient, input_gradient, delta_h, before, pool
            report['models'][name]['peak_allocated_mib'] = torch.cuda.max_memory_allocated(device) / 1024**2
            del optimizer, optimizer_groups, parameter_groups, criterion, scaler, parameter
        finally:
            handle.remove()
            if residual_handle is not None:
                residual_handle.remove()
            capture.clear()
            residual_inputs.clear()
            del model, model_cfg, head, projection
            gc.collect()
            torch.cuda.empty_cache()
    counts = report['models']
    report['additional_parameters_per_group'] = counts['residual']['parameter_count'] - counts['control']['parameter_count']
    require(report['additional_parameters_per_group'] == 8192, 'Unexpected residual parameter count')
    report['passed'] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment_root.resolve()
    report = dict(passed=False, experiment_root=str(root))
    try:
        run(root, report)
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        (root / 'preflight.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
