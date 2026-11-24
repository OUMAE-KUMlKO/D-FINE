#!/usr/bin/env python3
"""Verify fresh frontend initialization and shared gradients through frozen G5."""
import argparse
import gc
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run(args, report):
    from src.core import YAMLConfig
    from tools.preflight_boundary_score import (
        FrontendCapture, audit_training_output, compare_predictions, require, validate_losses,
    )
    from tools.preflight_query_content import gradient_summary, partition_losses
    from tools.train_boundary_query import criterion_inputs, guard_raw_losses
    from tools.train_query_content import (
        FrontendOnlyEMA, assert_frozen_g5_unchanged, freeze_g5_model, load_g5_checkpoint,
        query_optimizer_groups, set_training_mode, snapshot_frozen_g5,
    )

    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    cfg = YAMLConfig(args.config, train_dataloader={
        'total_batch_size': 2, 'num_workers': 0, 'shuffle': False, 'drop_last': True})
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    require(cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] == 0, 'DDF must remain off')
    loader = cfg.train_dataloader
    loader.set_epoch(0)
    loader.collate_fn.scales = [800]
    samples, targets = next(iter(loader))
    samples = samples.to(device)
    targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()}
               for t in targets]
    require(tuple(samples.shape) == (2, 3, 800, 800), 'Expected maximum-scale per-GPU batch')
    image = F.interpolate(samples[:1], (640, 640), mode='bilinear', align_corners=False)
    report.update(batch_shape=list(samples.shape), gt_counts=[len(t['labels']) for t in targets],
                  models={}, steps=[])
    reference = reference_init = reference_frontend = None
    for name, path in [('c_frontend', args.control_config), ('c_frontend_content', args.config)]:
        model_cfg = YAMLConfig(path) if name == 'c_frontend' else cfg
        model_cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.seed)
            model = model_cfg.model
        loaded = load_g5_checkpoint(model, args.checkpoint)
        freeze_g5_model(model)
        model.to(device).eval()
        require(all(p.requires_grad == n.startswith('frontend.') for n, p in model.named_parameters()),
                'Only frontend parameters may train')
        capture = FrontendCapture()
        handle = model.frontend.register_forward_hook(capture)
        with torch.no_grad():
            predictions = model(image)
            initialized = {k: capture.result[k].detach().cpu()
                           for k in ('content', 'boxes_unact', 'enc_logits', 'enc_boxes')}
            initialized.update({k: capture.result['pool'][k].detach().cpu()
                                for k in ('ids', 'selected_local')})
            frontend_state = {k: v.detach().cpu().clone() for k, v in model.frontend.state_dict().items()
                              if not k.startswith('content_head.')}
            if reference is None:
                reference = {k: predictions[k].detach().cpu() for k in ('pred_boxes', 'pred_logits')}
                reference_init, reference_frontend = initialized, frontend_state
                differences = {'pred_boxes': 0., 'pred_logits': 0.}
            else:
                differences = compare_predictions(predictions, reference)
                for k in initialized:
                    torch.testing.assert_close(initialized[k], reference_init[k], rtol=0, atol=0)
                for k in frontend_state:
                    torch.testing.assert_close(frontend_state[k], reference_frontend[k], rtol=0, atol=0)
                require(not model.frontend.detach_content_evidence, 'Shared evidence gradient is disabled')
                require(model.frontend.content_query_conditioned, 'Expected conditioned content head')
            require(not model.frontend.delta_projection.weight.count_nonzero(), 'C score output must start at zero')
        report['models'][name] = dict(checkpoint_load=loaded, max_absolute_error=differences,
                                     trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        handle.remove()
        capture.clear()
        del predictions, initialized, frontend_state
        if name == 'c_frontend':
            del model, model_cfg
            gc.collect()
            torch.cuda.empty_cache()

    frozen_state = snapshot_frozen_g5(model)
    criterion = cfg.criterion.to(device)
    guard_raw_losses(criterion)
    criterion.train()
    set_training_mode(model, frozen=True)
    optimizer = torch.optim.AdamW(query_optimizer_groups(model), betas=(.9, .999))
    scaler = torch.cuda.amp.GradScaler(init_scale=1024)
    ema = FrontendOnlyEMA(model, decay=.999, warmups=0)
    names, parameters = zip(*model.frontend.named_parameters())
    capture = FrontendCapture()
    handle = model.frontend.register_forward_hook(capture)

    def forward_losses(step=0):
        capture.clear()
        with torch.cuda.amp.autocast():
            outputs = model(samples, targets)
        with torch.cuda.amp.autocast(enabled=False):
            losses = criterion(criterion_inputs(outputs), targets, epoch=0, step=step, global_step=step)
        validate_losses(losses)
        audit_training_output(outputs, capture.result)
        require(capture.result['pool']['selected_evidence'].requires_grad, 'Shared evidence is detached')
        require(capture.result['content'].requires_grad, 'Content delta is detached')
        require(not capture.result['boxes_unact'].requires_grad, 'Original reference detach changed')
        return losses

    def require_g5_no_gradient():
        require(all(p.grad is None for n, p in model.named_parameters() if not n.startswith('frontend.')),
                'A frozen G5 parameter received a gradient')

    torch.cuda.reset_peak_memory_stats()
    try:
        for step in range(3):
            model.zero_grad(set_to_none=True)
            before = {n: p.detach().clone() for n, p in model.frontend.named_parameters()}
            losses = forward_losses(step)
            loss = sum(losses.values())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gradients = gradient_summary(names, [p.grad for p in parameters])
            require_g5_no_gradient()
            for n in ('delta_projection.weight', 'content_head.output_projection.weight'):
                require(gradients[n] > 0, f'Missing gradient: {n}')
            if step > 0:
                for n in ('projection.weight', 'content_head.query_gate.weight'):
                    require(gradients[n] > 0, f'Gradient did not open: {n}')
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .1)
            require(bool(torch.isfinite(norm)), 'Nonfinite gradient norm')
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            require(scaler.get_scale() >= scale, 'AMP skipped a preflight update')
            ema.update(model)
            changes = {n: float((p.detach() - before[n]).abs().max())
                       for n, p in model.frontend.named_parameters()}
            for n in ('delta_projection.weight', 'content_head.output_projection.weight'):
                require(changes[n] > 0, f'Parameter did not update: {n}')
            if step > 0:
                require(changes['projection.weight'] > 0, 'Shared projection did not update')
            report['steps'].append(dict(step=step, loss=float(loss.detach()), gradients=gradients,
                                        max_parameter_changes=changes, amp_scale=scaler.get_scale()))
            capture.clear()
            del losses, loss, before
        # Probe after zero output projections have opened, on separate fresh graphs.
        report['isolated_loss_gradients'] = {}
        for part in ('classification', 'localization', 'encoder'):
            model.zero_grad(set_to_none=True)
            losses = forward_losses()
            loss = partition_losses(losses)[part]
            loss.backward()
            gradients = gradient_summary(names, [p.grad for p in parameters])
            require_g5_no_gradient()
            require(gradients['projection.weight'] > 0, f'{part} did not reach shared projection')
            if part == 'encoder':
                require(all(v is None for n, v in gradients.items() if n.startswith('content_head.')),
                        'Pool supervision unexpectedly reached the content head')
                require(gradients['delta_projection.weight'] > 0, 'Pool supervision did not train C scoring')
            else:
                require(gradients['content_head.output_projection.weight'] > 0, 'Detection did not train content')
                require(all(v is None for n, v in gradients.items()
                            if n.startswith(('boundary_encoder.', 'fusion.', 'delta_projection.'))),
                        'Detection gradient unexpectedly passed through TopK scores')
            report['isolated_loss_gradients'][part] = gradients
            capture.clear()
            del losses, loss
        model.zero_grad(set_to_none=True)
        report['frozen_g5_unchanged'] = assert_frozen_g5_unchanged(model, ema, frozen_state)
        report['peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
        report['passed'] = True
    finally:
        handle.remove()


def main():
    from tools.preflight_boundary_score import write_report
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--control-config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error('seed must be between 0 and 2**32-1')
    report = dict(passed=False, checkpoint=args.checkpoint, seed=args.seed,
                  model_init_seed=args.seed, initialization='G5 EMA only; fresh frontend')
    try:
        run(args, report)
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        write_report(args.output, report)


if __name__ == '__main__':
    main()
