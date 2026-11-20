#!/usr/bin/env python3
"""Measure the trained content residual and normal/DN gradient alignment on fixed images."""
import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def summary(values):
    values = torch.cat([value.detach().float().cpu().flatten() for value in values])
    return dict(mean=values.mean().item(), median=values.median().item(),
                p90=values.quantile(.9).item(), max=values.max().item())


def main():
    from src.core import YAMLConfig
    from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy, box_iou
    from tools.preflight_boundary_score import FrontendCapture
    from tools.preflight_query_content import partition_losses
    from tools.train_boundary_query import criterion_inputs, guard_raw_losses
    from tools.train_query_content import freeze_c_model, set_training_mode

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True, help='Completed frozen probe checkpoint, model field')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    cfg = YAMLConfig(args.config, train_dataloader=dict(total_batch_size=1, num_workers=0,
                                                       shuffle=False, drop_last=True))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = cfg.model
    initial_head = {key: value.detach().clone() for key, value in model.frontend.content_head.state_dict().items()}
    state = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(state['model'], strict=True)
    trained_head = {key: value.detach().clone() for key, value in model.frontend.content_head.state_dict().items()}
    del state
    model.cuda().eval()
    loader = cfg.train_dataloader
    loader.set_epoch(0)
    loader.collate_fn.scales = [640]
    batches = []
    for index, (samples, targets) in enumerate(loader):
        batches.append((samples, targets))
        if index == 7:
            break
    capture = FrontendCapture()
    handle = model.frontend.register_forward_hook(capture)
    layer_outputs = {}

    def layer_capture(_module, _inputs, output):
        layer_outputs['first'] = output.detach().cpu()

    def decoder_capture(_module, _inputs, output):
        layer_outputs['pre_boxes'] = output[4].detach().cpu()

    first_handle = model.decoder.decoder.layers[0].register_forward_hook(layer_capture)
    decoder_handle = model.decoder.decoder.register_forward_hook(decoder_capture)
    values = {key: [] for key in ('content_ratio', 'first_layer_ratio', 'pre_box_change_px',
                                  'final_box_change_px', 'logit_change', 'residual_nonconstant_ratio',
                                  'coarse_iou', 'pre_iou_off', 'pre_iou_on', 'final_iou_off', 'final_iou_on',
                                  'pre_small_iou_off', 'pre_small_iou_on', 'final_small_iou_off', 'final_small_iou_on')}
    report = dict(checkpoint=args.checkpoint, inference_images=8, gradient_images=4,
                  sample_scope='first eight seeded, augmented training images; diagnostic only, not validation AP',
                  small_definition='GT area below 32x32 pixels at diagnostic input640, not COCO APs definition',
                  image_ids=[], gradients={})
    with torch.no_grad():
        for samples, targets in batches:
            image = samples.cuda()
            gt = targets[0]['boxes'].as_subclass(torch.Tensor).cpu()
            small = gt[:, 2:].prod(-1) * 640**2 < 32**2
            report['image_ids'].append(int(targets[0]['image_id'].item()))
            model.frontend.content_enabled = False
            output_off = {key: value.detach().cpu() for key, value in model(image).items()
                          if key in ('pred_boxes', 'pred_logits')}
            first_off, pre_off = layer_outputs['first'], layer_outputs['pre_boxes']
            selected_off = capture.result['pool']['selected_local'].detach().cpu()
            boxes_off = capture.result['boxes_unact'].detach().cpu()
            model.frontend.content_enabled = True
            output_on = model(image)
            pool = capture.result['pool']
            assert torch.equal(pool['selected_local'].cpu(), selected_off)
            assert torch.equal(capture.result['boxes_unact'].cpu(), boxes_off)
            delta = pool['content_delta'].detach().float().cpu()
            base = capture.result['content'].detach().float().cpu() - delta
            values['content_ratio'].append(delta.norm(dim=-1) / base.norm(dim=-1).clamp_min(1e-8))
            values['residual_nonconstant_ratio'].append(
                (delta - delta.mean(1, keepdim=True)).norm(dim=-1) / delta.norm(dim=-1).clamp_min(1e-8))
            values['first_layer_ratio'].append((layer_outputs['first'] - first_off).norm(dim=-1)
                                               / first_off.norm(dim=-1).clamp_min(1e-8))
            pre_on = layer_outputs['pre_boxes']
            final_on = output_on['pred_boxes'].detach().cpu()
            values['pre_box_change_px'].append((box_cxcywh_to_xyxy(pre_on) - box_cxcywh_to_xyxy(pre_off)).abs() * 640)
            values['final_box_change_px'].append((box_cxcywh_to_xyxy(final_on) - box_cxcywh_to_xyxy(output_off['pred_boxes'])).abs() * 640)
            values['logit_change'].append((output_on['pred_logits'].cpu() - output_off['pred_logits']).abs())
            if len(gt):
                for name, boxes in [('coarse', boxes_off.sigmoid()), ('pre_off', pre_off), ('pre_on', pre_on),
                                    ('final_off', output_off['pred_boxes']), ('final_on', final_on)]:
                    best = box_iou(box_cxcywh_to_xyxy(boxes[0]), box_cxcywh_to_xyxy(gt))[0].amax(0)
                    key = 'coarse_iou' if name == 'coarse' else name.replace('_', '_iou_', 1)
                    values[key].append(best)
                    if name != 'coarse' and small.any():
                        values[name.replace('_', '_small_iou_', 1)].append(best[small])
            capture.clear()
            del image, output_on
    first_handle.remove()
    decoder_handle.remove()
    handle.remove()
    report['residual_and_geometry'] = {key: summary(value) for key, value in values.items() if value}
    criterion = cfg.criterion.cuda()
    guard_raw_losses(criterion)
    freeze_c_model(model)
    set_training_mode(model, frozen=True)
    parameters = list(model.frontend.content_head.parameters())
    for phase, head_state in [('initial', initial_head), ('trained', trained_head)]:
        model.frontend.content_head.load_state_dict(head_state)
        phase_results = []
        for samples, targets in batches[:4]:
            image = samples.cuda()
            targets = [{key: value.cuda() if isinstance(value, torch.Tensor) else value
                        for key, value in target.items()} for target in targets]
            cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            vectors, loss_values = {}, {}
            for part in ('normal', 'dn'):
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(cuda_rng)
                model.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast():
                    outputs = model(image, targets)
                with torch.cuda.amp.autocast(enabled=False):
                    losses = criterion(criterion_inputs(outputs), targets, epoch=0, step=0, global_step=0)
                    if part == 'normal':
                        groups = partition_losses(losses)
                        loss = groups['classification'] + groups['localization']
                    else:
                        loss = sum(value for key, value in losses.items() if '_dn' in key)
                loss_values[part] = float(loss.detach())
                loss.backward()
                vectors[part] = torch.cat([torch.zeros_like(p).flatten() if p.grad is None else p.grad.detach().float().flatten()
                                           for p in parameters]).cpu()
                del outputs, losses, loss
                if part == 'normal':
                    del groups
            normal, dn = vectors['normal'], vectors['dn']
            phase_results.append(dict(image_id=int(targets[0]['image_id'].item()), losses=loss_values,
                                      normal_grad_norm=normal.norm().item(), dn_grad_norm=dn.norm().item(),
                                      dn_to_normal_ratio=(dn.norm() / normal.norm().clamp_min(1e-12)).item(),
                                      normal_dn_cosine=F.cosine_similarity(normal, dn, dim=0).item(),
                                      total_normal_cosine=F.cosine_similarity(normal + dn, normal, dim=0).item()))
        report['gradients'][phase] = phase_results
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
