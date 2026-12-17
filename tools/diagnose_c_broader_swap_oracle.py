#!/usr/bin/env python3
"""Frozen broader GT-assisted swaps, preserving the verified qualified-oracle prefix."""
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
from src.misc import dist_utils
from tools.c_broader_swap_oracle import plan_broader_swaps
from tools import diagnose_c_qualified_swap_oracle as qualified
from tools.diagnose_c_coarse_geometry_transfer import (
    annotation_order, distributed_padding_mask, verify_cached_batch,
)
from tools.evaluate_c_native_class_ranking import normalized_targets
from tools.evaluate_c_reranking_strength import build_model, write_json
from tools.train_g5_cache_adaptation_pair import snapshot_frozen_state, check_frozen_state
from tools.train_g5_wide_evidence_full120 import wide_training_context, validate_cache_counts

METHOD = 'frozen_broader_pool_matched_missed_oracle_preserving_qualified_prefix'
PREFIX_FIELDS = ('slots', 'positive_pool', 'negative_pool', 'gt_indices')


def to_cpu(values):
    return {key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
            for key, value in values.items()}


def verify_qualified_prefix(swaps, cached):
    count = len(cached['swaps']['slots'])
    mask = swaps['qualified'].cpu()
    if (len(mask) != len(swaps['slots']) or int(mask.sum()) != count
            or not bool(mask[:count].all()) or bool(mask[count:].any())):
        raise RuntimeError('Broader oracle must preserve exactly the qualified prefix')
    for key in PREFIX_FIELDS:
        if not torch.equal(swaps[key][:count].cpu(), cached['swaps'][key]):
            raise RuntimeError(f'24968 qualified prefix differs: {key}')
    return count


def original_reference_exact(current, cached, pool, index, gt_xyxy, gt_small, normalized):
    checks = [(f'final.{key}', current[key], cached['final']['original'][key])
              for key in ('pred_logits', 'pred_boxes', 'top300_indices')]
    checks += [('pool_ids', pool['ids'][index].cpu(), cached['pool_ids']),
               ('pool_boxes', pool['boxes'][index].cpu(), cached['pool_boxes']),
               ('selected_original', pool['selected_local'][index].cpu(), cached['selected_original']),
               ('gt_boxes', normalized['boxes'].cpu(), cached['gt_boxes']),
               ('gt_labels', normalized['labels'].cpu(), cached['gt_labels']),
               ('gt_xyxy', gt_xyxy, cached['gt_xyxy']), ('gt_small', gt_small, cached['gt_small'])]
    for name, actual, expected in checks:
        if actual.dtype != expected.dtype or not torch.equal(actual, expected):
            raise RuntimeError(f'24968 original reference differs: {name}')


def legacy_record(record):
    return dict(record, selected_oracle=record['selected_broader'],
                final=dict(original=record['final']['original'], oracle=record['final']['broader']))


def summarize(records):
    legacy = {image_id: legacy_record(record) for image_id, record in records.items()}
    result = qualified.summarize(legacy)
    groups = {group: {size: dict(count=0, own_capped_iou05_success=0, own_capped_iou075_success=0,
                                original_c_class_correct=0, coarse_iou_sum=0.)
                      for size in ('all', 'small')} for group in ('qualified', 'extra')}
    potential = dropped = 0
    for image_id, record in records.items():
        swaps = record['swaps']
        entrants = qualified.entrant_statistics(legacy[image_id])
        potential += swaps['potential_extra_count']
        dropped += swaps['dropped_extra_count']
        for group, group_mask in (('qualified', swaps['qualified']), ('extra', ~swaps['qualified'])):
            for size, size_mask in (('all', torch.ones_like(entrants['small'])), ('small', entrants['small'])):
                mask = group_mask & size_mask
                row = groups[group][size]
                row['count'] += int(mask.sum())
                row['original_c_class_correct'] += int(swaps['c_class_correct'][mask].sum())
                row['coarse_iou_sum'] += float(swaps['coarse_iou'][mask].double().sum())
                for threshold, key in ((.5, 'own_capped_iou05_success'), (.75, 'own_capped_iou075_success')):
                    row[key] += int((mask & (entrants['iou'] >= threshold)
                                     & entrants['gt_class_in_capped_top300']).sum())
    for group in groups.values():
        for row in group.values():
            row['coarse_iou_mean'] = row['coarse_iou_sum']/row['count'] if row['count'] else None
    result.update(entrant_groups=groups, potential_extra_candidates=potential,
                  dropped_extra_candidates=dropped,
                  group_interpretation='Identity groups preserve the old qualified slots, but all candidates run jointly in the broader decoder context; final predictions and own success are not isolated candidate effects.')
    return result


def run(args):
    dist_utils.setup_distributed(seed=0)
    rank, world = dist_utils.get_rank(), dist_utils.get_world_size()
    if world != 8:
        raise ValueError('Use one complete eight-GPU node')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    cfg, model, metadata = build_model(args)
    baseline = torch.load(args.baseline_cache, map_location='cpu', weights_only=False)
    prior = torch.load(args.qualified_cache, map_location='cpu', weights_only=False)
    if (metadata['epoch'] != 85 or round(100*metadata['expected_metrics'][0], 6) != 30.354534
            or any(cache['initialization']['expected_metrics'] != metadata['expected_metrics']
                   or cache['initialization']['checkpoint'] != metadata['checkpoint']
                   or len(cache['images']) != 548 for cache in (baseline, prior))):
        raise ValueError('Expected unchanged epoch85 EMA,24960 baseline and24968 qualified oracle')
    baseline, prior = baseline['images'], prior['images']
    front = model.frontend
    if (getattr(front, 'rank_by_native_class', False) or front.selection_penalty != 0
            or any(getattr(front, name, None) is not None for name in
                   ('quality_rank_head', 'neighbor_rank_head', 'fine_evidence_head',
                    'tangent_structure_head', 'coarse_geometry_head', 'query_gate'))):
        raise ValueError('Other C interventions must be absent')
    model.float().eval().requires_grad_(False)
    frozen = snapshot_frozen_state(model)
    model.to(device)
    criterion = cfg.criterion.to(device).eval()
    postprocessor = cfg.postprocessor.to(device).eval()
    loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    loader.generator = torch.Generator().manual_seed(100000+rank)
    sampler = loader.sampler
    if (len(loader.dataset) != 548 or loader.batch_size != 4 or loader.drop_last
            or not isinstance(sampler, torch.utils.data.DistributedSampler) or sampler.shuffle
            or sampler.rank != rank or sampler.num_replicas != world or sampler.drop_last
            or loader.dataset.remap_mscoco_category or not postprocessor.use_focal_loss
            or postprocessor.remap_mscoco_category or postprocessor.num_top_queries != 300):
        raise ValueError('Expected native548 validation, batch4/rank and original GPU Top300 postprocessor')
    records, padding_count, started = {}, 0, time.monotonic()
    with qualified.QualifiedSwapContext(model) as context, torch.no_grad(), torch.autocast('cuda', enabled=False):
        with wide_training_context(model, checkpoint_encoding=False) as execution:
            for batch_index, (images, targets) in enumerate(loader):
                if tuple(images.shape[-2:]) != (640, 640):
                    raise ValueError('Expected fixed640 validation')
                images = images.to(device)
                normalized = normalized_targets(targets, (640, 640), device)
                padding = distributed_padding_mask(rank, batch_index, loader.batch_size, world, 548, len(targets))
                context.selected_override = None
                original = model(images)
                verify_cached_batch(context, original, targets, normalized, baseline, off=True, padding=padding)
                pool, evidence = context.pool, context.raw_evidence
                matching = criterion.matcher(dict(pred_logits=pool['logits'], pred_boxes=pool['boxes']), normalized)['indices']
                selected, swaps = plan_broader_swaps(pool, original, normalized, matching, padding)
                originals, annotations = {}, {}
                for index, target in enumerate(targets):
                    if padding[index]:
                        continue
                    image_id = int(target['image_id'])
                    originals[index] = qualified.final_record(original, index)
                    annotations[index] = annotation_order(loader.dataset.coco, target, normalized[index])
                    original_reference_exact(originals[index], prior[image_id], pool, index,
                                             *annotations[index], normalized[index])
                    verify_qualified_prefix(swaps[index], prior[image_id])
                    prefix = selected[index].clone()
                    prefix[:] = pool['selected_local'][index]
                    count = len(prior[image_id]['swaps']['slots'])
                    prefix[swaps[index]['slots'][:count]] = swaps[index]['positive_pool'][:count]
                    if not torch.equal(prefix.cpu(), prior[image_id]['selected_oracle']):
                        raise RuntimeError('Preserved qualified prefix must reconstruct24968 selected identities exactly')
                try:
                    if batch_index == 0:
                        context.selected_override = pool['selected_local'].clone()
                        zero = model(images)
                        qualified.check_repeat(context, pool, evidence)
                        if any(not torch.equal(zero[key], original[key]) for key in ('pred_logits', 'pred_boxes')):
                            raise RuntimeError('Zero-swap predictions must remain exactly identical')
                    context.selected_override = selected
                    broader = model(images)
                    qualified.check_repeat(context, pool, evidence)
                finally:
                    context.selected_override = None
                unchanged = (selected == pool['selected_local']).all(-1)
                for key in ('pred_logits', 'pred_boxes'):
                    if not torch.equal(broader[key][unchanged], original[key][unchanged]):
                        raise RuntimeError('An unchanged image changed its final predictions')
                # Match native evaluator GPU postprocessing; retain its exact scores and pixel boxes.
                original_sizes = torch.stack([target['orig_size'].to(device) for target in targets])
                processed = dict(original=postprocessor(original, original_sizes),
                                 broader=postprocessor(broader, original_sizes))
                for index, target in enumerate(targets):
                    if padding[index]:
                        padding_count += 1
                        continue
                    image_id = int(target['image_id'])
                    cached = baseline[image_id]
                    if any(not torch.equal(value.cpu(), cached[key]) for value, key in
                           zip(matching[index], ('matched_pool_local', 'matched_gt'))):
                        raise RuntimeError('Current original pool matching differs from24960 cache')
                    gt_xyxy, gt_small = annotations[index]
                    gpu_records = {}
                    for mode in ('original', 'broader'):
                        values = processed[mode][index]
                        if (values['boxes'].shape != (300, 4) or values['scores'].shape != (300,)
                                or values['labels'].shape != (300,)
                                or not bool(torch.isfinite(values['boxes']).all() & torch.isfinite(values['scores']).all())):
                            raise RuntimeError('Expected300 finite native GPU-postprocessed detections')
                        gpu_records[mode] = to_cpu(values)
                    records[image_id] = dict(pool_ids=pool['ids'][index].cpu(), pool_boxes=pool['boxes'][index].cpu(),
                        selected_original=pool['selected_local'][index].cpu(), selected_broader=selected[index].cpu(),
                        swaps=to_cpu(swaps[index]), gt_boxes=normalized[index]['boxes'].cpu(),
                        gt_labels=normalized[index]['labels'].cpu(), gt_xyxy=gt_xyxy, gt_small=gt_small,
                        orig_size=original_sizes[index].cpu(), gpu_postprocessed=gpu_records,
                        final=dict(original=originals[index], broader=qualified.final_record(broader, index)))
            execution_report = validate_cache_counts(execution.report())
    check_frozen_state(model, frozen)
    if len(model.state_dict()) != 1284 or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise RuntimeError('Original1284-state frozen model must remain unchanged with no head or gradient')
    shards = [None]*world if rank == 0 else None
    torch.distributed.gather_object(dict(records=records, padding=padding_count), object_gather_list=shards, dst=0)
    if rank == 0:
        merged, padding_count = {}, 0
        for shard in shards:
            padding_count += shard['padding']
            for image_id, record in shard['records'].items():
                if image_id in merged:
                    raise RuntimeError('Duplicate nonpadding image')
                merged[image_id] = record
        if len(merged) != 548 or padding_count != 4:
            raise RuntimeError('Expected548 unique images and four forwarded padding images')
        summary = summarize(merged)
        if (summary['by_gt_size']['small']['gt_count'] != 26575
                or summary['entrant_groups']['qualified']['small']['count'] != 587):
            raise RuntimeError('Original GT set or preserved587 qualified-small identities changed')
        metadata.update(method=METHOD, source_entry=str(Path(__file__).resolve()),
            helper=str(ROOT/'tools/c_broader_swap_oracle.py'),
            baseline_cache=str(args.baseline_cache.resolve()), qualified_cache=str(args.qualified_cache.resolve()),
            training_updates=0, original_q_six_wide_g5_300queries=True, ddf=False,
            qualified_prefix='exact24968 slots/positive_pool/negative_pool/gt_indices, retained before extras',
            extra_qualification='original pool-Hungarian matched, unselected, original final budgeted GT missed; no coarseIoU/C-class-correct threshold',
            extra_order='original C score descending; remaining legal selected negatives ascending original C score',
            gt_assisted=True, deployable_selector=False, ap_evaluated=False,
            saved_gpu_postprocessing='original cfg.postprocessor on CUDA with native target.orig_size; CPU copies of original-image XYXY boxes/scores/labels for both cases; no CPU sigmoid or box reconstruction required')
        report = dict(passed=True, initialization=metadata, images=548, padding_excluded=padding_count,
            training_updates=0, frozen_state_exact=True, baseline24960_exact=True, original24968_exact=True,
            qualified_prefix24968_exact=True, original_pool_and_raw_evidence_exact=True,
            zero_swap_initial32_exact=True, retained_slot_content_and_q_evidence_exact=True,
            no_additional_sampling_per_forward=True, overrides_cleared=True, gpu_postprocessing_saved=True,
            execution_rank0=execution_report, summary=summary, elapsed_seconds=time.monotonic()-started,
            interpretation='Broader GT-assisted joint identity-swap oracle only. Qualified slot identities are preserved but their final predictions can change with extra candidates; group success is not single-candidate causality, independent recall, AP or a theoretical ceiling.')
        torch.save(dict(initialization=metadata, images=merged), args.output/'records.pt')
        write_json(args.output/'report.json', report)
        print(json.dumps(dict(passed=True, entrant_groups=summary['entrant_groups'],
                              potential_extra=summary['potential_extra_candidates'],
                              dropped_extra=summary['dropped_extra_candidates'])), flush=True)
    torch.distributed.barrier()
    dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output', 'baseline-cache'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--qualified-cache', type=Path, default=Path(
        '/cluster/home/zzy/D-FINE/output/c_qualified_swap_oracle_retry_20261217/results/records.pt'))
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == '__main__':
    main()
