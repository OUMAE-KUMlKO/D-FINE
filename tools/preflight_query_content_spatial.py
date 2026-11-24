#!/usr/bin/env python3
"""Check identical starts and real decoder gradients for spatial content inputs."""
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
    cfg = YAMLConfig(str(source / 'configs/spatial_adapter.yml'), train_dataloader={
        'total_batch_size': 2, 'num_workers': 0, 'shuffle': False, 'drop_last': True})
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
    groups = [('original', Path(manifest['original_config']), manifest['original_checkpoint']),
              ('mean_adapter', source / 'configs/mean_adapter.yml', manifest['checkpoint']),
              ('spatial_adapter', source / 'configs/spatial_adapter.yml', manifest['checkpoint'])]
    for name, config, checkpoint in groups:
        model_cfg = YAMLConfig(str(config))
        model_cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        # Registry defaults may retain options from the loader's spatial config.
        if name == 'original':
            model_cfg.yaml_cfg['DFINEBoundaryScore']['content_spatial_mode'] = 'none'
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            model = model_cfg.model
        loaded = load_trained_ema(model, checkpoint)
        model.to(device).eval()
        capture = FrontendCapture()
        handle = model.frontend.register_forward_hook(capture)
        try:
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
                    torch.testing.assert_close(value, reference[key], rtol=0, atol=0)
                report['models'][name] = dict(checkpoint_load=loaded, initial_all_tensors_equal=True,
                    parameter_count=sum(p.numel() for p in model.parameters()))
            capture.clear()
            del output, front, current
            if name == 'original':
                continue

            parameter = model.frontend.content_head.spatial_projection.weight
            require(not parameter.count_nonzero(), 'New projection must start at zero')
            require(not model.frontend.detach_content_evidence, 'Evidence must remain differentiable')
            criterion = model_cfg.criterion.to(device).train()
            guard_raw_losses(criterion)
            set_training_mode(model, frozen=True)  # BN eval only; native parameters remain trainable.
            optimizer = torch.optim.AdamW(pair_optimizer_groups(model, 'trainable'), betas=(.9, .999))
            scaler = torch.cuda.amp.GradScaler(init_scale=256)
            torch.manual_seed(0)
            report['steps'][name] = []
            torch.cuda.reset_peak_memory_stats(device)
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                capture.clear()
                with torch.cuda.amp.autocast():
                    output = model(samples, targets=targets)
                with torch.cuda.amp.autocast(enabled=False):
                    losses = criterion(criterion_inputs(output), targets, epoch=0, step=step, global_step=step)
                validate_losses(losses)
                audit_training_output(output, capture.result)
                spatial = capture.result['pool']['content_spatial_evidence']
                require(spatial.requires_grad, 'New spatial evidence was detached')
                require(not capture.result['boxes_unact'].requires_grad, 'Reference detach changed')
                localization = partition_losses(losses)['localization']
                loc_gradient, evidence_gradient = torch.autograd.grad(
                    localization, (parameter, spatial), retain_graph=True)
                require(bool(torch.isfinite(loc_gradient).all()) and bool(loc_gradient.abs().sum() > 0),
                        'Localization loss did not produce a finite nonzero new-projection gradient')
                require(bool(torch.isfinite(evidence_gradient).all()), 'Nonfinite spatial input gradient')
                if step:
                    require(bool(evidence_gradient.abs().sum() > 0), 'Spatial input path did not open')
                loss = sum(losses.values())
                before = parameter.detach().clone()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                require(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
                        and bool(parameter.grad.abs().sum() > 0), 'Invalid total new-projection gradient')
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .1)
                require(bool(torch.isfinite(norm)), 'Nonfinite gradient norm')
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                require(scaler.get_scale() >= old_scale, 'AMP skipped preflight update')
                change = float((parameter.detach() - before).abs().max())
                require(change > 0, 'New projection did not update')
                report['steps'][name].append(dict(step=step, loss=float(loss.detach()),
                    localization_gradient_norm=float(loc_gradient.float().norm()),
                    spatial_input_gradient_norm=float(evidence_gradient.float().norm()),
                    projection_max_change=change, amp_scale=scaler.get_scale()))
                capture.clear()
                del output, losses, loss, localization, loc_gradient, evidence_gradient, spatial, before
            report['models'][name]['peak_allocated_mib'] = torch.cuda.max_memory_allocated(device) / 1024**2
            del optimizer, criterion, scaler, parameter
        finally:
            handle.remove()
            capture.clear()
            del model, model_cfg
            gc.collect()
            torch.cuda.empty_cache()
    counts = report['models']
    require(counts['mean_adapter']['parameter_count'] == counts['spatial_adapter']['parameter_count'],
            'Adapter parameter counts differ')
    report['additional_parameters_per_group'] = counts['mean_adapter']['parameter_count'] - counts['original']['parameter_count']
    require(report['additional_parameters_per_group'] == 36864, 'Unexpected new parameter count')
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
