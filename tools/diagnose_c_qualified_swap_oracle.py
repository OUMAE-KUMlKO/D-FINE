#!/usr/bin/env python3
"""Frozen GT-targeted candidate swaps: causal potential, not a deployable selector."""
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
from tools.c_qualified_missed_ranking import build_qualified_missed_pairs, _final_coverage
from tools.diagnose_c_coarse_geometry_transfer import (
    annotation_order, coverage_masks, distributed_padding_mask, overlaps,
    transition_counts, verify_cached_batch, COVERAGES, THRESHOLDS,
)


@torch.no_grad()
def plan_qualified_swaps(pool, output, targets, indices, padding):
    pairs = build_qualified_missed_pairs(pool, output, targets, indices)
    selected = pool['selected_local'].detach().clone()
    swaps = []
    for batch, target in enumerate(targets):
        empty = selected.new_empty(0)
        record = {name: empty for name in ('slots', 'positive_pool', 'negative_pool', 'gt_indices')}
        if padding[batch]:
            swaps.append(record)
            continue
        positives = pairs['pos_pool_indices'][pairs['batch_indices'] == batch]
        source, destination = (value.detach().to(selected.device) for value in indices[batch])
        _, contributors = _final_coverage(output['pred_boxes'][batch], output['pred_logits'][batch],
                                          target['boxes'], target['labels'])
        matched = torch.zeros(pool['logits'].shape[1], device=selected.device, dtype=torch.bool)
        matched[source] = True
        slots = torch.where(~matched[selected[batch]] & ~contributors)[0]
        scores = pool['logits'][batch].amax(-1)
        positives = positives[scores[positives].argsort(descending=True, stable=True)]
        slots = slots[scores[selected[batch, slots]].argsort(stable=True)]
        count = min(len(positives), len(slots))
        if count:
            positives, slots = positives[:count], slots[:count]
            gt_map = torch.full_like(scores, -1, dtype=torch.long)
            gt_map[source] = destination
            record = dict(slots=slots, positive_pool=positives,
                          negative_pool=selected[batch, slots].clone(), gt_indices=gt_map[positives])
            selected[batch, slots] = positives
        if len(selected[batch].unique()) != selected.shape[1]:
            raise RuntimeError('Oracle swaps must retain unique candidate identities')
        swaps.append(record)
    return selected, swaps


class QualifiedSwapContext:
    """Regather existing C outputs before the installed Q evidence-cache hook."""
    def __init__(self, model):
        self.frontend = model.frontend
        front = self.frontend
        if (front.content_head is not None or front.content_attention or front.export_boundary_spatial
                or not front.export_boundary_evidence or not front.use_boundary_score):
            raise ValueError('Requires native content, mean boundary evidence and no spatial export/content head')
        self.selected_override = None
        self._handles = []
        self._clear()

    def _clear(self):
        self.raw_evidence = self.original_pool = self.pool = None
        self.original_output = self.output = None

    def _prepare(self, _module, _args):
        self._clear()

    def _capture(self, _module, args):
        self.raw_evidence = args[0].detach()

    def _regather(self, _module, _args, output):
        self.original_output = self.output = output
        self.original_pool = self.pool = output['pool']
        if self.selected_override is None:
            return None
        selected = self.selected_override.detach()
        if (selected.shape != self.pool['selected_local'].shape
                or any(len(row.unique()) != selected.shape[1] for row in selected)):
            raise RuntimeError('Expected the unchanged query count with unique oracle candidates')
        def gather(value):
            return value.gather(1, selected[..., None].expand(-1, -1, value.shape[-1]))
        evidence = gather(self.raw_evidence).reshape(selected.shape[0], selected.shape[1],
                                                    4, self.frontend.normal, self.frontend.evidence_dim)
        self.pool = dict(self.original_pool, selected_local=selected, selected_boundary_evidence=evidence)
        self.output = dict(output, pool=self.pool, content=gather(self.pool['memory']).detach(),
                           boxes_unact=gather(self.pool['coarse_unact']).detach())
        retained = selected == self.original_pool['selected_local']
        for key in ('content', 'boxes_unact'):
            if not torch.equal(self.output[key][retained], output[key][retained]):
                raise RuntimeError(f'Retained slot changed its original {key}')
            if self.output[key].requires_grad:
                raise RuntimeError('Original reference/content detach rules must hold')
        if not torch.equal(evidence[retained], self.original_pool['selected_boundary_evidence'][retained]):
            raise RuntimeError('Retained slot boundary evidence changed')
        return self.output

    def __enter__(self):
        self._handles = [self.frontend.register_forward_pre_hook(self._prepare),
                         self.frontend.boundary_encoder.register_forward_pre_hook(self._capture),
                         self.frontend.register_forward_hook(self._regather, prepend=True)]
        return self

    def __exit__(self, *_):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self.selected_override = None
        self._clear()


def check_repeat(context, pool, evidence):
    for key in ('ids', 'boxes', 'base_logits', 'logits', 'memory', 'coarse_unact', 'selection_scores', 'selected_local'):
        if not torch.equal(context.original_pool[key], pool[key]):
            raise RuntimeError(f'Repeated forward changed original C {key}')
    if not torch.equal(context.raw_evidence, evidence):
        raise RuntimeError('Repeated forward changed raw C boundary evidence')


def final_record(output, index):
    logits = output['pred_logits'][index]
    return dict(pred_boxes=output['pred_boxes'][index].cpu(), pred_logits=logits.cpu(),
                top300_indices=logits.sigmoid().flatten().topk(300).indices.cpu())


def entrant_statistics(record):
    swap, final = record['swaps'], record['final']['oracle']
    slots, gt = swap['slots'], swap['gt_indices']
    labels = record['gt_labels'][gt]
    logits, boxes = final['pred_logits'], final['pred_boxes']
    paired_iou = overlaps(boxes[slots], record['gt_xyxy'])[torch.arange(len(slots)), gt]
    classes = logits.shape[-1]
    ranks = torch.empty(logits.numel(), dtype=torch.long)
    ranks[logits.sigmoid().flatten().argsort(descending=True, stable=True)] = torch.arange(1, logits.numel()+1)
    identities = slots * classes + labels
    top = final['top300_indices']
    capped = torch.zeros_like(top, dtype=torch.bool)
    for label in (top % classes).unique():
        capped[torch.where(top % classes == label)[0][:100]] = True
    return dict(iou=paired_iou, gt_probability=logits.sigmoid()[slots, labels],
                gt_class_global_rank=ranks[identities], argmax_correct=logits[slots].argmax(-1) == labels,
                gt_class_in_top300=torch.isin(identities, top),
                gt_class_in_capped_top300=torch.isin(identities, top[capped]), small=record['gt_small'][gt])


def summarize(records):
    result = {area: dict(gt_count=0, targeted_gt=0, coverage={}) for area in ('all', 'small')}
    entrants = []
    retained = dict(count=0, changed_boxes=0, changed_argmax=0, box_abs_sum=0., probability_abs_sum=0.,
                    max_abs_box_change_input_pixels=0.)
    for record in records.values():
        targeted = torch.zeros_like(record['gt_small'])
        targeted[record['swaps']['gt_indices']] = True
        masks = {mode: coverage_masks(value['pred_boxes'], value['pred_logits'], record['gt_xyxy'],
                                     record['gt_labels'], top_indices=value['top300_indices'])
                 for mode, value in record['final'].items()}
        for area, subset in (('all', torch.ones_like(targeted)), ('small', record['gt_small'])):
            row = result[area]
            row['gt_count'] += int(subset.sum())
            row['targeted_gt'] += int((subset & targeted).sum())
            for kind in COVERAGES:
                for threshold in THRESHOLDS:
                    entry = row['coverage'].setdefault(kind, {}).setdefault(threshold, {})
                    for group, mask in (('all_gt', subset), ('targeted_gt', subset & targeted),
                                        ('other_gt', subset & ~targeted)):
                        counts = transition_counts(masks['original'][kind][threshold],
                                                   masks['oracle'][kind][threshold], mask)
                        destination = entry.setdefault(group, {})
                        for key, value in counts.items():
                            if key != 'old_final_already_covered_fraction':
                                destination[key] = destination.get(key, 0) + value
        entrants.append(entrant_statistics(record))
        same = record['selected_original'] == record['selected_oracle']
        old, new = record['final']['original'], record['final']['oracle']
        box_delta = (old['pred_boxes'][same] - new['pred_boxes'][same]).abs() * 640
        prob_delta = (old['pred_logits'][same].sigmoid() - new['pred_logits'][same].sigmoid()).abs()
        retained['count'] += int(same.sum())
        retained['changed_boxes'] += int((box_delta > 0).any(-1).sum())
        retained['changed_argmax'] += int((old['pred_logits'][same].argmax(-1) != new['pred_logits'][same].argmax(-1)).sum())
        retained['box_abs_sum'] += float(box_delta.sum())
        retained['probability_abs_sum'] += float(prob_delta.sum())
        retained['max_abs_box_change_input_pixels'] = max(retained['max_abs_box_change_input_pixels'], float(box_delta.max()))
    joined = {key: torch.cat([value[key] for value in entrants]) for key in entrants[0]}
    for area, subset in (('all', torch.ones_like(joined['small'])), ('small', joined['small'])):
        count = int(subset.sum())
        row = dict(count=count)
        for key in ('iou', 'gt_probability', 'gt_class_global_rank', 'argmax_correct', 'gt_class_in_top300',
                    'gt_class_in_capped_top300'):
            row[key+'_mean'] = float(joined[key][subset].double().mean()) if count else None
        for label, threshold in THRESHOLDS.items():
            row['capped_gt_class_coverage_'+label] = int(((joined['iou'] >= threshold)
                & joined['gt_class_in_capped_top300'] & subset).sum())
            row['capped_gt_class_coverage_fraction_'+label] = (
                row['capped_gt_class_coverage_'+label] / count if count else None)
        result[area]['entered_candidates'] = row
    retained['mean_abs_box_change_input_pixels'] = retained.pop('box_abs_sum') / (retained['count']*4)
    retained['mean_abs_probability_change'] = retained.pop('probability_abs_sum') / (retained['count']*10)
    return dict(by_gt_size=result, retained_queries=retained)


def run(args):
    from src.misc import dist_utils
    from tools.evaluate_c_native_class_ranking import normalized_targets
    from tools.evaluate_c_reranking_strength import build_model, write_json
    from tools.train_g5_cache_adaptation_pair import snapshot_frozen_state, check_frozen_state
    from tools.train_g5_wide_evidence_full120 import wide_training_context, validate_cache_counts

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
    if (metadata['epoch'] != 85 or round(100*metadata['expected_metrics'][0], 6) != 30.354534
            or baseline['initialization']['expected_metrics'] != metadata['expected_metrics']
            or len(baseline['images']) != 548):
        raise ValueError('Expected unchanged epoch85 EMA AP30.354534 and the24960 baseline cache')
    baseline = baseline['images']
    front = model.frontend
    if (getattr(front, 'rank_by_native_class', False) or front.selection_penalty != 0
            or any(getattr(front, name, None) is not None for name in
                   ('quality_rank_head', 'fine_evidence_head', 'tangent_structure_head', 'coarse_geometry_head', 'query_gate'))):
        raise ValueError('Other C interventions must be absent')
    model.float().eval().requires_grad_(False)
    frozen = snapshot_frozen_state(model)
    model.to(device)
    criterion = cfg.criterion.to(device).eval()
    loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    loader.generator = torch.Generator().manual_seed(100000+rank)
    sampler = loader.sampler
    if (len(loader.dataset) != 548 or loader.batch_size != 4 or loader.drop_last
            or not isinstance(sampler, torch.utils.data.DistributedSampler) or sampler.shuffle
            or sampler.rank != rank or sampler.num_replicas != world or sampler.drop_last
            or loader.dataset.remap_mscoco_category or not cfg.postprocessor.use_focal_loss
            or cfg.postprocessor.remap_mscoco_category):
        raise ValueError('Expected fixed548 val, unshuffled eight-rank batch4 and native class-query Top300')
    records, padding_count, started = {}, 0, time.monotonic()
    with QualifiedSwapContext(model) as context, torch.no_grad(), torch.autocast('cuda', enabled=False):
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
                selected, swaps = plan_qualified_swaps(pool, original, normalized, matching, padding)
                if batch_index == 0:
                    context.selected_override = pool['selected_local'].clone()
                    zero = model(images)
                    check_repeat(context, pool, evidence)
                    if any(not torch.equal(zero[key], original[key]) for key in ('pred_logits', 'pred_boxes')):
                        raise RuntimeError('Zero-swap predictions must remain exactly identical')
                context.selected_override = selected
                oracle = model(images)
                check_repeat(context, pool, evidence)
                unchanged = (selected == pool['selected_local']).all(-1)
                for key in ('pred_logits', 'pred_boxes'):
                    if not torch.equal(oracle[key][unchanged], original[key][unchanged]):
                        raise RuntimeError('An unchanged image changed its final predictions')
                for index, target in enumerate(targets):
                    if padding[index]:
                        padding_count += 1
                        continue
                    image_id = int(target['image_id'])
                    cached = baseline[image_id]
                    if any(not torch.equal(value.cpu(), cached[key]) for value, key in
                           zip(matching[index], ('matched_pool_local', 'matched_gt'))):
                        raise RuntimeError('Current original pool matching differs from cached matching')
                    gt_xyxy, gt_small = annotation_order(loader.dataset.coco, target, normalized[index])
                    records[image_id] = dict(pool_ids=pool['ids'][index].cpu(), pool_boxes=pool['boxes'][index].cpu(),
                        selected_original=pool['selected_local'][index].cpu(), selected_oracle=selected[index].cpu(),
                        swaps={key: value.cpu() for key, value in swaps[index].items()},
                        gt_boxes=normalized[index]['boxes'].cpu(), gt_labels=normalized[index]['labels'].cpu(),
                        gt_xyxy=gt_xyxy, gt_small=gt_small,
                        final=dict(original=final_record(original, index), oracle=final_record(oracle, index)))
            execution_report = validate_cache_counts(execution.report())
    check_frozen_state(model, frozen)
    shards = [None] * world if rank == 0 else None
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
        if summary['by_gt_size']['small']['gt_count'] != 26575:
            raise RuntimeError('Original annotation small-GT count changed')
        report = dict(passed=True, initialization=metadata, baseline_cache=str(args.baseline_cache.resolve()),
            images=548, padding_excluded=padding_count, training_updates=0, frozen_state_exact=True,
            baseline_cache_exact=True, original_pool_and_raw_evidence_exact=True, zero_swap_initial32_exact=True,
            retained_slot_content_and_q_evidence_exact=True, no_additional_sampling_per_forward=True,
            execution_rank0=execution_report, summary=summary, elapsed_seconds=time.monotonic()-started,
            interpretation='GT-conditioned oracle identity swaps only; not a deployable method, AP, or one-to-one recall. '
                           'Coverage is perGT. Other queries can change through decoder interaction. '
                           'Entrant global ranks use stable descending score order; budget membership uses native Top300.')
        torch.save(dict(initialization=metadata, images=merged), args.output/'records.pt')
        write_json(args.output/'report.json', report)
        print(json.dumps(dict(passed=True, summary=summary)), flush=True)
    torch.distributed.barrier()
    dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output', 'baseline-cache'):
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
