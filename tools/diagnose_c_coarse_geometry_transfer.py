#!/usr/bin/env python3
"""One ON validation pass: transfer of C coarse geometry gains to final coverage."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
THRESHOLDS = {'0.5': .5, '0.75': .75}
COVERAGES = ('geometry', 'top300', 'top300_per_class100')


def overlaps(boxes, gt_xyxy):
    # Preserve the existing coarse-coverage arithmetic: corners in source dtype,
    # then double precision overlap with normalized original annotation boxes.
    xyxy = torch.cat((boxes[:, :2] - boxes[:, 2:] / 2,
                      boxes[:, :2] + boxes[:, 2:] / 2), -1).double()
    gt = gt_xyxy.double()
    lower = torch.maximum(xyxy[:, None, :2], gt[None, :, :2])
    upper = torch.minimum(xyxy[:, None, 2:], gt[None, :, 2:])
    intersection = (upper - lower).clamp_min(0).prod(-1)
    union = ((xyxy[:, 2:] - xyxy[:, :2]).clamp_min(0).prod(-1)[:, None]
             + (gt[:, 2:] - gt[:, :2]).clamp_min(0).prod(-1)[None] - intersection)
    return intersection / union.clamp_min(torch.finfo(torch.float64).tiny)


def coverage_masks(boxes, logits, gt_xyxy, gt_labels, topk=300, max_dets=100, top_indices=None):
    """Each GT is counted independently; this is not COCO one-to-one matching."""
    iou = overlaps(boxes, gt_xyxy)
    classes = logits.shape[-1]
    if top_indices is None:
        top_indices = logits.sigmoid().flatten().topk(min(topk, logits.numel())).indices
    queries, labels = top_indices // classes, top_indices % classes
    class_match = labels[:, None] == gt_labels[None]
    capped = torch.zeros_like(labels, dtype=torch.bool)
    for label in labels.unique():
        positions = torch.where(labels == label)[0]
        capped[positions[:max_dets]] = True
    return {
        'geometry': {key: (iou >= threshold).any(0) for key, threshold in THRESHOLDS.items()},
        'top300': {key: ((iou[queries] >= threshold) & class_match).any(0)
                   for key, threshold in THRESHOLDS.items()},
        'top300_per_class100': {
            key: ((iou[queries] >= threshold) & class_match & capped[:, None]).any(0)
            for key, threshold in THRESHOLDS.items()},
    }


def coarse_groups(old, new):
    return dict(gain=new & ~old, loss=old & ~new, shared=old & new, neither=~(old | new))


def transition_counts(old, new, group):
    count = int(group.sum())
    old_count = int((old & group).sum())
    return dict(gt_count=count, old_covered=old_count, new_covered=int((new & group).sum()),
                gain=int((~old & new & group).sum()), loss=int((old & ~new & group).sum()),
                shared=int((old & new & group).sum()), neither=int((~old & ~new & group).sum()),
                old_final_already_covered_fraction=old_count/count if count else None)


def summarize_records(records):
    summary = {area: dict(gt_count=0, coarse_original_covered=0, coarse_geometry_covered=0,
                         coarse_original_max_iou_sum=0., coarse_geometry_max_iou_sum=0.,
                         coarse_groups={}) for area in ('all', 'small')}
    for record in records.values():
        selected = record['selected_local']
        old_iou = overlaps(record['coarse_boxes_original'][selected], record['gt_xyxy']).amax(0)
        new_iou = overlaps(record['coarse_boxes_geometry'][selected], record['gt_xyxy']).amax(0)
        groups = coarse_groups(old_iou >= .5, new_iou >= .5)
        final = {mode: coverage_masks(value['pred_boxes'], value['pred_logits'], record['gt_xyxy'],
                                     record['gt_labels'], top_indices=value['top300_indices'])
                 for mode, value in record['final'].items()}
        for area, subset in (('all', torch.ones_like(record['gt_small'])), ('small', record['gt_small'])):
            row = summary[area]
            row['gt_count'] += int(subset.sum())
            row['coarse_original_covered'] += int(((old_iou >= .5) & subset).sum())
            row['coarse_geometry_covered'] += int(((new_iou >= .5) & subset).sum())
            row['coarse_original_max_iou_sum'] += float(old_iou[subset].sum())
            row['coarse_geometry_max_iou_sum'] += float(new_iou[subset].sum())
            for group_name, group in groups.items():
                entry = row['coarse_groups'].setdefault(group_name, dict(gt_count=0, final={}))
                entry['gt_count'] += int((group & subset).sum())
                for kind in COVERAGES:
                    for threshold in THRESHOLDS:
                        counts = transition_counts(final['original'][kind][threshold],
                                                   final['geometry'][kind][threshold], group & subset)
                        target = entry['final'].setdefault(kind, {}).setdefault(threshold, {})
                        for key, value in counts.items():
                            if key != 'old_final_already_covered_fraction':
                                target[key] = target.get(key, 0) + value
    for row in summary.values():
        for name in ('original', 'geometry'):
            row[f'coarse_{name}_mean_max_iou'] = row.pop(f'coarse_{name}_max_iou_sum') / row['gt_count']
        row['final'] = {}
        for kind in COVERAGES:
            row['final'][kind] = {}
            for threshold in THRESHOLDS:
                entries = [group['final'][kind][threshold] for group in row['coarse_groups'].values()]
                row['final'][kind][threshold] = {
                    key: sum(entry[key] for entry in entries) for key in entries[0]}
                counts = row['final'][kind][threshold]
                counts['old_final_already_covered_fraction'] = counts['old_covered']/counts['gt_count']
        for group in row['coarse_groups'].values():
            for by_threshold in group['final'].values():
                for counts in by_threshold.values():
                    counts['old_final_already_covered_fraction'] = (
                        counts['old_covered']/counts['gt_count'] if counts['gt_count'] else None)
    return summary


def annotation_order(coco, target, normalized):
    from tools.evaluate_c_reranking_strength import annotation_boxes
    image_id = int(target['image_id'])
    image = coco.imgs[image_id]
    width, height = image['width'], image['height']
    annotations = []
    for annotation in coco.imgToAnns[image_id]:
        x, y, w, h = annotation['bbox']
        if (not annotation.get('iscrowd', 0)
                and min(width, x+w) > max(0, x) and min(height, y+h) > max(0, y)):
            annotations.append(annotation)
    xyxy, small = annotation_boxes(coco, image_id)
    labels = torch.tensor([item['category_id'] for item in annotations], dtype=torch.int64)
    areas = target['area'].new_tensor([item['area'] for item in annotations])
    normalized_xyxy = torch.cat((normalized['boxes'][:, :2] - normalized['boxes'][:, 2:]/2,
                                 normalized['boxes'][:, :2] + normalized['boxes'][:, 2:]/2), -1).cpu()
    if (not torch.equal(labels, normalized['labels'].cpu())
            or not torch.equal(areas.cpu(), target['area'].cpu())
            or xyxy.shape != normalized_xyxy.shape
            or not torch.allclose(xyxy, normalized_xyxy.double(), atol=1e-6, rtol=0)):
        raise RuntimeError(f'Original annotation order/areas do not match validation GT: {image_id}')
    return xyxy, small


def distributed_padding_mask(rank, batch_index, per_rank_batch_size, world_size, dataset_len, batch_size):
    return [rank + (batch_index * per_rank_batch_size + index) * world_size >= dataset_len
            for index in range(batch_size)]


def padding_diagnostic(pool, index, cached, *, rank, batch_index, batch_size, image_id):
    ids = pool['ids'][index].cpu()
    cached_ids = cached['pool']['ids']
    cached_positions = {int(candidate): position for position, candidate in enumerate(cached_ids)}
    current_positions = [position for position, candidate in enumerate(ids) if int(candidate) in cached_positions]
    aligned_positions = [cached_positions[int(ids[position])] for position in current_positions]
    difference = (pool['base_logits'][index].cpu()[current_positions]
                  - cached['pool']['base_logits'][aligned_positions]).abs()
    selected_ids = ids[pool['selected_local'][index].cpu()]
    return dict(rank=rank, batch_index=batch_index, batch_size=batch_size, image_id=image_id,
                pool_ids_order_exact=torch.equal(ids, cached_ids),
                pool_ids_set_exact=torch.equal(ids.sort().values, cached_ids.sort().values),
                selected_order_exact=torch.equal(selected_ids, cached['modes']['original']['selected_ids']),
                common_candidates=len(current_positions),
                common_candidate_base_logits_max_abs_difference=float(difference.max()) if difference.numel() else None)


def verify_cached_batch(context, output, targets, normalized, baseline, *, off, padding):
    old, new = context.original_pool, context.pool
    for key, value in old.items():
        if key != 'boxes' and isinstance(value, torch.Tensor) and not torch.equal(value, new[key]):
            raise RuntimeError(f'Geometry changed the original C field {key}')
    for index, target in enumerate(targets):
        if padding[index]:
            continue
        image_id = int(target['image_id'])
        cached = baseline[image_id]
        for key in ('ids', 'boxes', 'base_logits', 'logits'):
            if not torch.equal(old[key][index].cpu(), cached['pool'][key]):
                raise RuntimeError(f'Baseline cache pool mismatch: image={image_id}, key={key}')
        for key in ('boxes', 'labels'):
            if not torch.equal(normalized[index][key].cpu(), cached['gt_'+key]):
                raise RuntimeError(f'Baseline cache GT mismatch: image={image_id}, key={key}')
        original = cached['modes']['original']
        local = old['selected_local'][index].cpu()
        if (not torch.equal(local, original['selected_local'])
                or not torch.equal(old['ids'][index].cpu()[local], original['selected_ids'])):
            raise RuntimeError(f'Selected candidates/order changed: image={image_id}')
        if off:
            for key in ('pred_boxes', 'pred_logits'):
                if not torch.equal(output[key][index].cpu(), original[key]):
                    raise RuntimeError(f'OFF final prediction differs from cache: image={image_id}, key={key}')


def run(args):
    from src.misc import dist_utils
    from tools.c_coarse_boundary_geometry import CoarseBoundaryGeometryHead, CoarseBoundaryGeometryContext
    from tools.evaluate_c_native_class_ranking import normalized_targets
    from tools.evaluate_c_reranking_strength import build_model, write_json
    from tools.train_g5_cache_adaptation_pair import snapshot_frozen_state, check_frozen_state
    from tools.train_g5_wide_evidence_full120 import wide_training_context, validate_cache_counts

    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Use one complete eight-GPU node')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    cfg, model, metadata = build_model(args)
    baseline_payload = torch.load(args.baseline_cache, map_location='cpu', weights_only=False)
    baseline = baseline_payload['images']
    checkpoint = torch.load(args.geometry_checkpoint, map_location='cpu', weights_only=False)
    if (metadata['epoch'] != 85 or round(100*metadata['expected_metrics'][0], 6) != 30.354534
            or baseline_payload['initialization']['expected_metrics'] != metadata['expected_metrics']
            or checkpoint['initialization']['expected_metrics'] != metadata['expected_metrics']
            or checkpoint['step'] != 200 or not checkpoint['original_detector_frozen'] or len(baseline) != 548):
        raise ValueError('Expected epoch85 original EMA, unchanged baseline cache and frozen step200 geometry head')
    front = model.frontend
    if (getattr(front, 'rank_by_native_class', False) or front.selection_penalty != 0
            or any(getattr(front, name, None) is not None for name in
                   ('quality_rank_head', 'fine_evidence_head', 'tangent_structure_head', 'coarse_geometry_head', 'query_gate'))):
        raise ValueError('Other C interventions must be absent')
    head = CoarseBoundaryGeometryHead()
    head.load_state_dict(checkpoint['head'], strict=True)
    if sum(parameter.numel() for parameter in head.parameters()) != 1540:
        raise ValueError('Expected the 1,540 parameter geometry head')
    context = CoarseBoundaryGeometryContext(model, head)
    model.float().eval().requires_grad_(False)
    frozen = snapshot_frozen_state(model)
    model.to(device)
    loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    loader.generator = torch.Generator().manual_seed(100000+rank)
    if (len(loader.dataset) != 548 or loader.batch_size != 4 or loader.drop_last
            or loader.dataset.remap_mscoco_category or not cfg.postprocessor.use_focal_loss
            or cfg.postprocessor.remap_mscoco_category):
        raise ValueError('Expected fixed640 full548 VisDrone val, batch4 per GPU, native focal Top300')
    sampler = loader.sampler
    if (not isinstance(sampler, torch.utils.data.DistributedSampler) or sampler.shuffle
            or sampler.rank != rank or sampler.num_replicas != 8 or sampler.drop_last):
        raise ValueError('Padding slots require the original unshuffled DistributedSampler rank/world')
    records, padding_diagnostics, start = {}, [], time.monotonic()
    with context, torch.no_grad(), torch.autocast('cuda', enabled=False):
        with wide_training_context(model, checkpoint_encoding=False) as execution:
            for batch_index, (images, targets) in enumerate(loader):
                if tuple(images.shape[-2:]) != (640, 640):
                    raise ValueError('Expected fixed640 validation images')
                images = images.to(device)
                normalized = normalized_targets(targets, (640, 640), device)
                padding = distributed_padding_mask(rank, batch_index, loader.batch_size, 8,
                                                   len(loader.dataset), len(targets))
                if batch_index == 0:
                    context.enabled = False
                    off_output = model(images)
                    verify_cached_batch(context, off_output, targets, normalized, baseline, off=True, padding=padding)
                    del off_output
                context.enabled = True
                output = model(images)
                verify_cached_batch(context, output, targets, normalized, baseline, off=False, padding=padding)
                on_top = output['pred_logits'].sigmoid().flatten(1).topk(300, dim=1).indices.cpu()
                old_logits = torch.stack([baseline[int(target['image_id'])]['modes']['original']['pred_logits']
                                          for target in targets]).to(device)
                old_top = old_logits.sigmoid().flatten(1).topk(300, dim=1).indices.cpu()
                for index, target in enumerate(targets):
                    image_id = int(target['image_id'])
                    cached = baseline[image_id]
                    if padding[index]:
                        padding_diagnostics.append(padding_diagnostic(context.original_pool, index, cached,
                            rank=rank, batch_index=batch_index, batch_size=len(targets), image_id=image_id))
                        continue
                    gt_xyxy, gt_small = annotation_order(loader.dataset.coco, target, normalized[index])
                    original = cached['modes']['original']
                    records[image_id] = dict(
                        pool_ids=cached['pool']['ids'], selected_local=original['selected_local'],
                        selected_ids=original['selected_ids'], coarse_boxes_original=cached['pool']['boxes'],
                        coarse_boxes_geometry=context.pool['boxes'][index].cpu(),
                        gt_boxes=cached['gt_boxes'], gt_labels=cached['gt_labels'],
                        gt_xyxy=gt_xyxy, gt_small=gt_small,
                        final=dict(original={**{key: original[key] for key in ('pred_boxes', 'pred_logits')},
                                             'top300_indices': old_top[index]},
                                   geometry={**{key: output[key][index].cpu() for key in ('pred_boxes', 'pred_logits')},
                                             'top300_indices': on_top[index]}))
            execution_report = validate_cache_counts(execution.report())
    check_frozen_state(model, frozen)
    shards = [None] * 8 if rank == 0 else None
    torch.distributed.gather_object(dict(records=records, padding_diagnostics=padding_diagnostics),
                                    object_gather_list=shards, dst=0)
    if rank == 0:
        merged, total, padding_diagnostics = {}, 0, []
        for shard in shards:
            total += len(shard['records'])
            padding_diagnostics.extend(shard['padding_diagnostics'])
            for image_id, record in shard['records'].items():
                if image_id in merged:
                    raise RuntimeError('A nonpadding image was recorded more than once')
                merged[image_id] = record
        if len(merged) != 548 or total != 548 or len(padding_diagnostics) != 4:
            raise RuntimeError('Expected exactly548 nonpadding records and four separate padding diagnostics')
        summary = summarize_records(merged)
        small = summary['small']
        if (small['gt_count'], small['coarse_original_covered'], small['coarse_geometry_covered']) != (26575, 19151, 19815):
            raise RuntimeError(f'Coarse coverage did not reproduce24963: {small}')
        metadata.update(geometry_checkpoint=str(args.geometry_checkpoint.resolve()),
                        baseline_cache=str(args.baseline_cache.resolve()))
        report = dict(passed=True, initialization=metadata, images=548, training_updates=0,
            geometry_on_images=548, off_cache_check_images=32, sampler_padding_records_removed=4,
            padding_diagnostics=padding_diagnostics,
            dtype='float32', frozen_state_exact=True, pool_and_gt_cache_exact=True,
            selected_candidates_and_order_exact=True, off_first_batch_predictions_exact=True,
            original_coarse_coverage_reproduced=True, execution_rank0=execution_report,
            annotation_order='labels/areas exact; normalized coordinates within1e-6 due to resize/float32; '
                             'actual validation GT versus baseline cache exact',
            interpretation='Per-GT coverage is not one-to-one matching or AP. Geometry uses all300 final queries; '
                           'class coverage uses native sigmoid flattened class-query Top300, then per-class max100. '
                           'Small means original annotation area<1024. Coarse groups use selected original/new boxes atIoU0.5.',
            summary=summary, elapsed_seconds=time.monotonic()-start)
        torch.save(dict(initialization=metadata, images=merged, padding_diagnostics=padding_diagnostics),
                   args.output/'records.pt')
        write_json(args.output/'report.json', report)
        print(json.dumps(dict(passed=True, small=summary['small'])), flush=True)
    torch.distributed.barrier()
    dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output', 'geometry-checkpoint', 'baseline-cache'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
