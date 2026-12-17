#!/usr/bin/env python3
"""Frozen-detector short test of boundary-conditioned candidate geometry initialization."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy, box_iou
from tools.c_coarse_boundary_geometry import CoarseBoundaryGeometryHead, CoarseBoundaryGeometryContext
from tools.train_c_quality_rank_head import (
    build_model, evaluate_model, wide_training_context, validate_cache_counts,
    snapshot_frozen_state, check_frozen_state, write_json,
)

METHOD = 'frozen_original_c_matching_boundary_conditioned_coarse_geometry'
STEPS, DATA_EPOCH, HEAD_PARAMETERS = 200, 85, 1540
LR = 1e-4


def build_experiment(args, device):
    cfg, model, metadata = build_model(args)
    if metadata['epoch'] != DATA_EPOCH or round(100*metadata['expected_metrics'][0], 6) != 30.354534:
        raise ValueError('Expected the original epoch86 best EMA with AP30.354534')
    front = model.frontend
    if (getattr(front, 'rank_by_native_class', False) or front.selection_penalty != 0
            or any(getattr(front, name, None) is not None for name in
                   ('quality_rank_head', 'fine_evidence_head', 'tangent_structure_head',
                    'coarse_geometry_head', 'query_gate'))):
        raise ValueError('Other C interventions must be absent')
    frozen = snapshot_frozen_state(model)
    model.to(device).eval()
    torch.manual_seed(0)
    head = CoarseBoundaryGeometryHead().to(device).float().eval()
    if sum(parameter.numel() for parameter in head.parameters()) != HEAD_PARAMETERS:
        raise RuntimeError('Expected exactly 1,540 new geometry parameters')
    context = CoarseBoundaryGeometryContext(model, head)
    criterion = cfg.criterion.to(device).eval()
    if (criterion.weight_dict.get('loss_bbox') != 5 or criterion.weight_dict.get('loss_giou') != 2
            or criterion.weight_dict.get('loss_ddf', 0.) != 0. or criterion.boxes_weight_format is not None):
        raise ValueError('Expected original L1/GIoU weights5/2, unweighted boxes and disabled DDF')
    metadata.update(method=METHOD, seed=0, attempted_steps=STEPS, data_epoch=DATA_EPOCH,
        head_parameters=HEAD_PARAMETERS, head='zero-initialized Linear384->4',
        intervention='candidate geometry initialization after original C selection; not C rescoring',
        evidence='detached original C boundary evidence; no additional image sampling',
        detached_evidence_and_unact='frozen-detector probe only; this module is not a full-detector training implementation',
        supervision='fixed Hungarian from original C pool logits and unmodified coarse boxes; L1/GIoU only',
        matching_recomputed_on_corrected_boxes=False, bbox_weight=5., giou_weight=2.,
        num_gt_normalization='all-rank mean GT count clamped to at least one',
        original_detector_frozen=True, original_batchnorm_frozen=True,
        initialization_component='ema.module', evaluation_component='model', new_ema=False,
        detector_mode='FP32 eval/no_grad; only registered geometry head trained externally through DDP',
        optimizer='AdamW', lr=LR, weight_decay=0., clip_grad_norm=1., dtype='float32',
        train_batch_size=16, val_batch_size=32, image_size=[640, 640],
        num_queries=300, candidate_pool=1200, g5_layers=6, ddf_weight=0.,
        scoring_selection_content_and_q_evidence_unchanged=True, decoder_reference_boxes_detached=True,
        coverage_box_semantics='ON pool1200/native300/selected300 use corrected pool boxes; '
                              'native300 denotes native-score indices, not uncorrected geometry; OFF uses original boxes',
        preflight_updates_discarded=True, checkpoint_payload='head/optimizer plus source checkpoint reference',
        geometry_statistics='global training batch, fixed original pool matches, before current optimizer update; not final AP',
        further_confirmation_rule='positive AP/APs at both100/200 and approximately +0.15 AP/+0.10 APs versus original')
    return cfg, model, head, context, criterion, frozen, metadata


def check_trainable(model, head):
    active = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if active != {id(parameter) for parameter in head.parameters()} or model.frontend.coarse_geometry_head is not head:
        raise RuntimeError('Only the registered geometry head may be trainable')
    if any(module.training for module in model.modules()
           if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)):
        raise RuntimeError('Original BatchNorm must stay frozen in evaluation mode')
    if any(parameter.grad is not None for parameter in model.parameters() if not parameter.requires_grad):
        raise RuntimeError('A frozen original parameter received a gradient')


def check_context(context):
    old, new = context.original_pool, context.pool
    if old['boxes'].shape[1:] != (1200, 4) or old['selected_local'].shape[1] != 300:
        raise RuntimeError('Original C pool1200 and selected300 are required')
    for key, value in old.items():
        if key != 'boxes' and isinstance(value, torch.Tensor) and not torch.equal(value, new[key]):
            raise RuntimeError(f'Geometry changed the original C field {key}')
    for key, value in context.original_output.items():
        if key not in ('enc_boxes', 'boxes_unact', 'pool') and isinstance(value, torch.Tensor):
            if not torch.equal(value, context.output[key]):
                raise RuntimeError(f'Geometry changed the original frontend output {key}')
    reference = context.output['boxes_unact']
    if reference.requires_grad or context.output['content'].requires_grad:
        raise RuntimeError('Original decoder reference/content detach rules must remain intact')
    if any(value.requires_grad for value in context.inputs()):
        raise RuntimeError('Geometry inputs must be detached from the frozen detector')
    if context.enabled:
        geometry = context.geometry
        selected = geometry['unact'].gather(1, old['selected_local'][..., None].expand(-1, -1, 4))
        if (not torch.equal(reference, selected) or not torch.equal(new['boxes'], geometry['boxes'])
                or not torch.equal(context.output['enc_boxes'], geometry['boxes'])
                or not bool(geometry['valid'].all())):
            raise RuntimeError('Actual frontend geometry is invalid or differs from the new head')
        if not float(geometry['actual_delta_pixels'].detach().abs().max()) <= 4.001:
            raise RuntimeError('Actual boundary displacement exceeds the four-pixel limit')
    return dict(original_scores_selection_content_q_evidence_exact=True, reference_and_inputs_detached=True)


def detector_forward(model, context, images, inspect=False):
    with torch.no_grad(), wide_training_context(model, checkpoint_encoding=False) as execution:
        output = model(images)
        stats = model.boundary_content.last_stats
        if (not model.first_sampling_enabled or not stats['enabled'] or not stats['dn_exact']
                or stats['dn_queries'] != 0 or output['pred_boxes'].shape[1:] != (300, 4)):
            raise RuntimeError('Original Q and the 300-query evaluation interface must remain active')
        report = validate_cache_counts(execution.report()) if inspect else None
        invariant = check_context(context)
    return output, dict(invariants=invariant, execution=report)


def initial_prediction_check(model, context, loader, device):
    images = next(iter(loader))[0].to(device)
    context.enabled = False
    disabled, _ = detector_forward(model, context, images, inspect=True)
    context.enabled = True
    enabled, report = detector_forward(model, context, images, inspect=True)
    if (not all(torch.equal(disabled[key], enabled[key]) for key in ('pred_logits', 'pred_boxes'))
            or not torch.equal(context.original_pool['boxes'], context.pool['boxes'])
            or not torch.equal(context.original_output['boxes_unact'], context.output['boxes_unact'])):
        raise RuntimeError('Zero geometry head must exactly reproduce original predictions and coarse boxes')
    return dict(on_off_predictions_exact=True, initial_coarse_boxes_exact=True, **report)


@torch.no_grad()
def geometry_statistics(original, corrected, targets, indices):
    old, new, gt = [], [], []
    for index, (src, dst) in enumerate(indices):
        old.append(original[index, src])
        new.append(corrected[index, src])
        gt.append(targets[index]['boxes'][dst])
    old, new, gt = torch.cat(old), torch.cat(new), torch.cat(gt)
    old_iou = box_iou(box_cxcywh_to_xyxy(old), box_cxcywh_to_xyxy(gt))[0].diag()
    new_iou = box_iou(box_cxcywh_to_xyxy(new), box_cxcywh_to_xyxy(gt))[0].diag()
    rows = []
    for mask in (old_iou < .5, old_iou >= .5):
        delta = new_iou[mask]-old_iou[mask]
        rows.append(torch.stack((mask.sum(), old_iou[mask].sum(), new_iou[mask].sum(),
                                 (delta > 0).sum(), (delta < 0).sum())))
    totals = torch.stack(rows).double()
    torch.distributed.all_reduce(totals)
    result = {}
    for name, values in zip(('original_iou_lt_0_5', 'original_iou_ge_0_5'), totals.tolist()):
        count, old_sum, new_sum, improved, worsened = values
        result[name] = dict(count=int(count), original_mean_iou=old_sum/count if count else None,
            corrected_mean_iou=new_sum/count if count else None,
            mean_iou_delta=(new_sum-old_sum)/count if count else None,
            improved=int(improved), worsened=int(worsened))
    return result


def train_batch(model, head, context, parallel, criterion, optimizer, images, targets, inspect):
    optimizer.zero_grad(set_to_none=True)
    _, execution = detector_forward(model, context, images, inspect)
    original = dict(pred_logits=context.original_pool['logits'], pred_boxes=context.original_pool['boxes'])
    with torch.no_grad():
        indices = criterion.matcher(original, targets)['indices']
    geometry = parallel(*context.inputs())
    errors = {}
    for key in ('boxes', 'unact'):
        errors[key] = float((geometry[key].detach()-context.geometry[key]).abs().max())
        if not torch.allclose(geometry[key].detach(), context.geometry[key], rtol=1e-6, atol=1e-6):
            raise RuntimeError(f'Recomputed {key} differs from actual frontend geometry')
    normalizer = images.new_tensor(sum(len(target['labels']) for target in targets))
    torch.distributed.all_reduce(normalizer)
    normalizer = float((normalizer/dist_utils.get_world_size()).clamp(min=1))
    losses = criterion.loss_boxes(dict(pred_boxes=geometry['boxes']), targets, indices, normalizer)
    if set(losses) != {'loss_bbox', 'loss_giou'} or any(not bool(torch.isfinite(value)) for value in losses.values()):
        raise RuntimeError('Expected finite original L1 and GIoU losses only')
    loss = sum(value*criterion.weight_dict[key] for key, value in losses.items())
    if not bool(torch.isfinite(loss)):
        raise RuntimeError('Nonfinite weighted geometry loss')
    loss.backward()
    if any(parameter.grad is None for parameter in head.parameters()):
        raise RuntimeError('Both geometry readout tensors must participate in the loss')
    gradients = torch.cat([parameter.grad.flatten() for parameter in head.parameters()])
    if not bool(torch.isfinite(gradients).all()) or not float(gradients.norm()) > 0:
        raise RuntimeError('Geometry-head gradients must be finite and nonzero')
    sync_error = None
    if inspect:
        average = gradients.clone()
        torch.distributed.all_reduce(average)
        average.div_(dist_utils.get_world_size())
        sync_error = float((gradients-average).abs().max())
        if not torch.allclose(gradients, average, rtol=1e-5, atol=1e-7):
            raise RuntimeError('Geometry-head gradients are not synchronized across ranks')
        check_trainable(model, head)
    norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.))
    if not math.isfinite(norm):
        raise RuntimeError('Nonfinite FP32 geometry-head gradient norm')
    statistics = geometry_statistics(original['pred_boxes'], geometry['boxes'].detach(), targets, indices)
    optimizer.step()
    return dict(loss=float(loss.detach()), unweighted_losses={key: float(value.detach()) for key, value in losses.items()},
        gt_normalizer=normalizer, preclip_norm=norm, gradient_sync_max_abs=sync_error,
        actual_recomputed_max_abs_error=errors, fixed_original_matches_global_batch=statistics,
        requested_boundary_displacement_abs_mean_pixels=float(geometry['delta_pixels'].detach().abs().mean()),
        actual_boundary_displacement_abs_mean_pixels=float(geometry['actual_delta_pixels'].detach().abs().mean()),
        actual_boundary_displacement_abs_max_pixels=float(geometry['actual_delta_pixels'].detach().abs().max()),
        clamped_fraction=float(geometry['clamped_mask'].float().mean()), local_displacement_statistics=True,
        **execution)


def evaluate_geometry(cfg, model, criterion, loader, device, context):
    result = evaluate_model(cfg, model, criterion, loader, device, DATA_EPOCH)
    result.update(scoring_intervention=False, geometry_intervention=context.enabled,
                  original_selection_unchanged=True, original_detector_frozen=True,
                  trainable_parameters=HEAD_PARAMETERS)
    check_context(context)
    return result


def save_evaluation(cfg, model, head, context, criterion, optimizer, loader, device, output, step, metadata):
    result = evaluate_geometry(cfg, model, criterion, loader, device, context)
    comparison = dict(step=step, geometry_on=result, original_metrics12=metadata['expected_metrics'],
        geometry_minus_original_points=[100*(a-b) for a, b in zip(result['metrics12'], metadata['expected_metrics'])])
    if dist_utils.is_main_process():
        write_json(output/f'comparison_step_{step:03d}.json', comparison)
        torch.save(dict(head={key: value.detach().cpu() for key, value in head.state_dict().items()},
            optimizer=optimizer.state_dict(), step=step, method=METHOD, initialization=metadata,
            source_checkpoint=metadata['checkpoint'], source_component='ema.module', metrics=result,
            original_detector_frozen=True), output/f'geometry_step_{step:03d}.pth')
        print(json.dumps(dict(step=step, geometry_minus_original_points=comparison['geometry_minus_original_points'])), flush=True)
    torch.distributed.barrier()
    return comparison


def run(args):
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected exactly one complete eight-GPU node')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    output = args.output.resolve()
    if rank == 0:
        if args.phase == 'preflight':
            output.mkdir(parents=True, exist_ok=False)
        else:
            report = json.loads((output/'preflight.json').read_text())
            metadata = report['initialization']
            if (not report['passed'] or len(report['ranks']) != 8 or metadata['method'] != METHOD
                    or metadata['checkpoint'] != str(args.checkpoint.resolve())
                    or metadata['config'] != str(args.config.resolve())
                    or metadata['head_parameters'] != HEAD_PARAMETERS or metadata['lr'] != LR
                    or metadata['attempted_steps'] != STEPS or (output/'training_started.json').exists()):
                raise ValueError('Training requires this experiment\'s passed preflight and fresh output')
    torch.distributed.barrier()
    cfg, model, head, context, criterion, frozen, metadata = build_experiment(args, device)
    val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    val_loader.generator = torch.Generator().manual_seed(100000+rank)
    attempts = 2 if args.phase == 'preflight' else STEPS
    with context:
        check_trainable(model, head)
        if args.phase == 'preflight':
            initial_check = initial_prediction_check(model, context, val_loader, device)
            initial = evaluate_geometry(cfg, model, criterion, val_loader, device, context)
            if initial['metrics12'] != metadata['expected_metrics']:
                raise RuntimeError('Zero geometry head must exactly reproduce all twelve original metrics')
            if rank == 0:
                write_json(output/'initial_evaluation.json', dict(geometry_on=initial, original_metrics_exact=True, **initial_check))
                write_json(output/'settings.json', metadata)
                write_json(output/'source.json', dict(source=str(ROOT), entry=str(Path(__file__).resolve()),
                    module=str(ROOT/'tools/c_coarse_boundary_geometry.py'), config=metadata['config'],
                    checkpoint=metadata['checkpoint'], reference=str(args.reference.resolve())))
        parallel = torch.nn.parallel.DistributedDataParallel(head, device_ids=[device.index], broadcast_buffers=False)
        optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0., betas=(.9, .999))
        train_loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
        train_loader.generator = torch.Generator().manual_seed(rank)
        train_loader.sampler.seed = 0
        train_loader.set_epoch(DATA_EPOCH)
        train_loader.sampler.set_epoch(DATA_EPOCH)
        if len(train_loader) != 404 or train_loader.batch_size != 2:
            raise ValueError('Expected 404 batches with global batch16')
        dist_utils.setup_seed(rank)
        iterator = iter(train_loader)
        traces, checks, evaluations = [], [], {}
        start = time.monotonic()
        if rank == 0 and args.phase == 'train':
            write_json(output/'training_started.json', metadata)
        for step in range(attempts):
            images, targets = next(iterator)
            if tuple(images.shape[-2:]) != (640, 640):
                raise RuntimeError('This short test requires the existing fixed640 late-stage augmentation')
            traces.append([int(target['image_id']) for target in targets])
            images = images.to(device)
            targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                        for key, value in target.items()} for target in targets]
            row = train_batch(model, head, context, parallel, criterion, optimizer, images, targets,
                              inspect=args.phase == 'preflight')
            row.update(step=step+1, successful_updates=step+1, skipped_updates=0,
                       elapsed_seconds=time.monotonic()-start)
            if args.phase == 'preflight':
                checks.append(row)
            if rank == 0:
                with (output/f'{args.phase}_metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                if step == 0 or (step+1) % 20 == 0:
                    print(json.dumps(dict(phase=args.phase, step=step+1, loss=row['loss'],
                                         elapsed_seconds=row['elapsed_seconds'])), flush=True)
            del images, targets
            if args.phase == 'train' and step+1 in (100, 200):
                evaluations[str(step+1)] = save_evaluation(cfg, model, head, context, criterion,
                    optimizer, val_loader, device, output, step+1, metadata)
        check_frozen_state(model, frozen)
        check_trainable(model, head)
        gathered = dist_utils.all_gather(dict(rank=rank, successful_updates=attempts, skipped_updates=0,
            original_parameters_and_buffers_exact=True, records=checks, input_trace=traces))
        if args.phase == 'train':
            context.enabled = False
            disabled = evaluate_geometry(cfg, model, criterion, val_loader, device, context)
            if disabled['metrics12'] != metadata['expected_metrics']:
                raise RuntimeError('OFF must exactly reproduce all twelve original metrics')
            check_frozen_state(model, frozen)
            context.enabled = True
            if rank == 0:
                write_json(output/'off_evaluation.json', dict(original_off=disabled, original_metrics_exact=True))
                write_json(output/'final_comparison.json', dict(passed=True, initialization=metadata,
                    evaluations=evaluations, original_off=disabled, off_metrics_exact=True, frozen_state_exact=True,
                    successful_updates=attempts, skipped_updates=0, elapsed_seconds=time.monotonic()-start))
        if rank == 0:
            write_json(output/f'{args.phase}.json', dict(passed=True, phase=args.phase, initialization=metadata,
                ranks=gathered, successful_updates=attempts, skipped_updates=0,
                preflight_updates_discarded=args.phase == 'preflight', frozen_state_exact=True,
                elapsed_seconds=time.monotonic()-start))
            print(json.dumps(dict(phase=args.phase, passed=True, successful_updates=attempts)), flush=True)
    dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--phase', choices=('preflight', 'train'), required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
