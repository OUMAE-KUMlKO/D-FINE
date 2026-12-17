#!/usr/bin/env python3
"""Observe full encoder geometry versus native C pool/selection on 32 training images."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def decode_positions(regression, anchors_unact):
    anchors = anchors_unact.expand_as(regression)
    anchor_valid = torch.isfinite(anchors).all(-1)
    regression_valid = torch.isfinite(regression).all(-1)
    unact = regression + anchors
    valid = anchor_valid & regression_valid & torch.isfinite(unact).all(-1)
    return dict(boxes=unact.sigmoid(), anchor_valid=anchor_valid,
                regression_valid=regression_valid, valid=valid)


def reconcile_pool_boxes(boxes, pool_ids, native_pool_boxes):
    if not torch.allclose(boxes[pool_ids], native_pool_boxes, atol=1e-5, rtol=1e-5):
        raise RuntimeError('Full-position box computation disagrees with native pool boxes')
    error = float((boxes[pool_ids] - native_pool_boxes).abs().max())
    result = boxes.clone()
    result[pool_ids] = native_pool_boxes
    return result, error


def xyxy(boxes):
    return torch.cat((boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2), -1)


def analyze_candidates(boxes, valid, logits, pool_ids, selected_local, gt_boxes, gt_labels, small, level_ids):
    """Per-GT geometry; ranks retain every encoder position, including invalid anchors."""
    if not bool(torch.isfinite(logits).all()):
        raise RuntimeError('Native logits must be finite for a meaningful original-score ranking')
    first, second = xyxy(boxes[valid]), xyxy(gt_boxes)
    intersection = (torch.minimum(first[:, None, 2:], second[None, :, 2:])
                    - torch.maximum(first[:, None, :2], second[None, :, :2])).clamp(min=0).prod(-1)
    union = ((first[:, 2:] - first[:, :2]).clamp(min=0).prod(-1)[:, None]
             + (second[:, 2:] - second[:, :2]).clamp(min=0).prod(-1)[None] - intersection)
    ious = boxes.new_zeros((len(boxes), len(gt_boxes)))
    ious[valid] = intersection / union.clamp(min=1e-12)
    selected_ids = pool_ids[selected_local]
    best = dict(full=ious.max(0).values, pool=ious[pool_ids].max(0).values,
                selected=ious[selected_ids].max(0).values)
    scores, native_class = logits.max(-1)
    order = scores.argsort(descending=True, stable=True)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(1, len(order) + 1, device=order.device)
    cutoff = scores[pool_ids].min()
    in_pool = torch.zeros_like(valid).scatter_(0, pool_ids, True)
    thresholds = {}
    for threshold in (.3, .5):
        covered = {key: value >= threshold for key, value in best.items()}
        if bool((covered['selected'] & ~covered['pool']).any()) or bool((covered['pool'] & ~covered['full']).any()):
            raise RuntimeError('Native selected/pool/full geometric coverage must be nested')
        missing = covered['full'] & ~covered['pool']
        gt_index = missing.nonzero(as_tuple=True)[0]
        eligible = (ious[:, gt_index] >= threshold) & valid[:, None]
        rank_matrix = ranks[:, None].expand_as(eligible).masked_fill(~eligible, len(boxes) + 1)
        native_rank, candidate_id = rank_matrix.min(0)
        labels = gt_labels[gt_index]
        outside = dict(gt_index=gt_index, candidate_id=candidate_id, native_rank=native_rank,
            gt_class_probability=logits[candidate_id, labels].sigmoid(),
            native_class_correct=native_class[candidate_id] == labels,
            any_eligible_native_class_correct=(eligible & (native_class[:, None] == labels[None])).any(0),
            level=level_ids[candidate_id], native_max_probability=scores[candidate_id].sigmoid(),
            candidate_iou=ious[candidate_id, gt_index], tied_with_pool_cutoff=scores[candidate_id] == cutoff)
        thresholds[str(threshold)] = dict(covered=covered, full_without_pool=missing,
            pool_without_selected=covered['pool'] & ~covered['selected'], no_full=~covered['full'],
            outside_candidate=outside)
    return dict(gt_boxes=gt_boxes, gt_labels=gt_labels, small=small, best_iou=best, thresholds=thresholds,
                pool_cutoff_ties=dict(total=int((scores == cutoff).sum()),
                                     outside_pool=int(((scores == cutoff) & ~in_pool).sum())))


def summarize_records(records):
    result = {}
    small = torch.cat([record['small'] for record in records])
    best = {key: torch.cat([record['best_iou'][key] for record in records]) for key in ('full', 'pool', 'selected')}
    for group, mask in dict(all=torch.ones_like(small), small=small, other=~small).items():
        count = int(mask.sum())
        row = dict(gt_count=count, mean_max_iou={key: float(value[mask].mean()) if count else None
                                               for key, value in best.items()}, at_iou={})
        for threshold in ('0.3', '0.5'):
            values = [record['thresholds'][threshold] for record in records]
            stats = dict(covered={key: int(torch.cat([v['covered'][key] for v in values])[mask].sum())
                                  for key in ('full', 'pool', 'selected')})
            for key in ('full_without_pool', 'pool_without_selected', 'no_full'):
                stats[key] = int(torch.cat([v[key] for v in values])[mask].sum())
            selected_rows = []
            for record, value in zip(records, values):
                outside = value['outside_candidate']
                eligible = record['small'][outside['gt_index']]
                if group == 'other':
                    eligible = ~eligible
                elif group == 'all':
                    eligible = torch.ones_like(eligible)
                selected_rows.append({key: tensor[eligible] for key, tensor in outside.items()})
            joined = {key: torch.cat([entry[key] for entry in selected_rows]) for key in selected_rows[0]}
            n = len(joined['native_rank'])
            stats['outside_candidate'] = dict(count=n)
            if n:
                ranks = joined['native_rank'].float()
                stats['outside_candidate'].update(native_rank_mean=float(ranks.mean()),
                    native_rank_min=int(ranks.min()), native_rank_max=int(ranks.max()),
                    gt_class_probability_mean=float(joined['gt_class_probability'].mean()),
                    native_class_correct=int(joined['native_class_correct'].sum()),
                    any_eligible_native_class_correct=int(joined['any_eligible_native_class_correct'].sum()),
                    tied_with_pool_cutoff=int(joined['tied_with_pool_cutoff'].sum()),
                    level_counts={str(int(level)): int((joined['level'] == level).sum())
                                  for level in joined['level'].unique()})
            row['at_iou'][threshold] = stats
        result[group] = row
    return result


class FullCandidateObserver:
    def __init__(self, frontend):
        self.frontend = frontend
        self.collect_full = True
        self.pool = self.full = None

    @torch.no_grad()
    def before(self, _module, inputs):
        self.pool = self.full = None
        if not self.collect_full:
            return
        memory, logits, anchors, _feature, bbox_head, _score_head, spatial_shapes = inputs
        counts = [int(height) * int(width) for height, width in spatial_shapes]
        if memory.shape[0] != 1 or sum(counts) != memory.shape[1]:
            raise RuntimeError('Expected one image and encoder length equal to the sum of spatial areas')
        decoded = decode_positions(bbox_head(memory), anchors)
        self.full = {key: value[0].detach().cpu() for key, value in decoded.items()}
        self.full.update(logits=logits[0].detach().cpu(), level_counts=counts,
            level_ids=torch.cat([torch.full((count,), level, dtype=torch.long) for level, count in enumerate(counts)]))

    def after(self, _module, _inputs, output):
        self.pool = {key: output['pool'][key][0].detach().cpu() for key in
                     ('ids', 'boxes', 'base_logits', 'logits', 'selected_local')}

    def __enter__(self):
        self.handles = [self.frontend.register_forward_pre_hook(self.before),
                        self.frontend.register_forward_hook(self.after)]
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    from src.misc import dist_utils
    from tools.diagnose_c_shared_training import prepare_sample
    from tools.evaluate_c_reranking_strength import build_model, write_json
    from tools.train_g5_wide_evidence_full120 import wide_training_context, validate_cache_counts

    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected one complete eight-GPU node')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    cfg, model, metadata = build_model(args)
    if metadata['epoch'] != 85 or abs(metadata['expected_metrics'][0] * 100 - 30.354534) > 1e-5:
        raise ValueError('Expected the same epoch86 EMA initialization as prior C diagnostics')
    model.to(device).eval()
    for key in ('img_folder', 'ann_file'):
        cfg.yaml_cfg['val_dataloader']['dataset'][key] = cfg.yaml_cfg['train_dataloader']['dataset'][key]
    dataset = cfg.val_dataloader.dataset
    chosen = random.Random(0).sample(range(len(dataset)), 32)
    records = {}
    with FullCandidateObserver(model.frontend) as observer:
        for offset, index in enumerate(chosen[rank::8]):
            images, target, small = prepare_sample(dataset, index, device)
            with torch.no_grad(), torch.autocast('cuda', enabled=False), \
                    wide_training_context(model, checkpoint_encoding=False) as execution:
                if offset == 0:
                    observer.collect_full = False
                    original = model(images)
                    original_pool = observer.pool
                observer.collect_full = True
                observed = model(images)
                if offset == 0 and (any(not torch.equal(original[key], observed[key])
                                       for key in ('pred_logits', 'pred_boxes'))
                        or any(not torch.equal(original_pool[key], observer.pool[key]) for key in original_pool)):
                    raise RuntimeError('Full-position observation changed native predictions or the C pool')
                cache = validate_cache_counts(execution.report())
            full, pool = observer.full, observer.pool
            boxes, error = reconcile_pool_boxes(full['boxes'], pool['ids'], pool['boxes'])
            selected_ids = pool['ids'][pool['selected_local']]
            record = analyze_candidates(boxes, full['valid'], full['logits'], pool['ids'], pool['selected_local'],
                target['boxes'].detach().cpu(), target['labels'].detach().cpu(), small.cpu(), full['level_ids'])
            counts = dict(full_positions=len(boxes), full_anchor_valid=int(full['anchor_valid'].sum()),
                full_regression_nonfinite=int((~full['regression_valid']).sum()), full_valid=int(full['valid'].sum()),
                valid_anchor_regression_nonfinite=int((full['anchor_valid'] & ~full['regression_valid']).sum()),
                pool_positions=len(pool['ids']), pool_invalid=int((~full['valid'][pool['ids']]).sum()),
                pool_invalid_anchor=int((~full['anchor_valid'][pool['ids']]).sum()),
                selected_positions=len(selected_ids), selected_invalid=int((~full['valid'][selected_ids]).sum()),
                selected_invalid_anchor=int((~full['anchor_valid'][selected_ids]).sum()))
            per_level = [dict(level=level, positions=count,
                anchor_valid=int(full['anchor_valid'][full['level_ids'] == level].sum()),
                valid=int(full['valid'][full['level_ids'] == level].sum()))
                for level, count in enumerate(full['level_counts'])]
            record.update(image_id=int(target['image_id']), dataset_index=index, candidate_counts=counts,
                per_level_counts=per_level, pool_box_max_abs_error=error,
                first_image_identity_checked=offset == 0, execution=cache,
                proposals=dict(boxes=boxes, logits=full['logits'], valid=full['valid'],
                    pool_ids=pool['ids'], selected_ids=selected_ids, level_ids=full['level_ids']))
            records[record['image_id']] = record
    if any(parameter.requires_grad or parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError('Read-only observer must keep all model parameters frozen')
    shards = dist_utils.all_gather(records)
    if rank == 0:
        merged = {key: value for shard in shards for key, value in shard.items()}
        if len(merged) != 32 or sum(len(shard) for shard in shards) != 32:
            raise RuntimeError('Expected exactly 32 unique training images')
        rows = list(merged.values())
        counts = {key: sum(row['candidate_counts'][key] for row in rows) for key in rows[0]['candidate_counts']}
        per_level = [{key: (level if key == 'level' else sum(row['per_level_counts'][level][key] for row in rows))
                      for key in rows[0]['per_level_counts'][level]} for level in range(len(rows[0]['per_level_counts']))]
        summary = summarize_records(rows)
        report = dict(passed=True, initialization=metadata, images=32, world_size=8, updates=0,
            candidate_counts=counts, per_level_counts=per_level, summary=summary,
            verification=dict(identity_images=sum(row['first_image_identity_checked'] for row in rows),
                pool_box_max_abs_error=max(row['pool_box_max_abs_error'] for row in rows),
                native_pool_boxes_scattered_in_analysis_copy=True, new_image_sampling=False),
            methodology=dict(dataset='seed0 fixed32 training images through validation fixed640 transforms',
                geometry='Per-GT max IoU; one candidate may cover multiple GT, not one-to-one matching or AP',
                invalid='Finite anchors checked before sigmoid; also require finite regression and unactivated boxes',
                rank='All encoder positions, native logits.amax(-1), descending; ties use ascending position index',
                outside='Highest-native-score eligible candidate, not best-IoU candidate; native class correctness is not final detection correctness',
                scope='No GT-driven forward selection, no training; coverage is not decoder recoverability'),
            per_image=[{key: row[key] for key in ('image_id', 'dataset_index', 'candidate_counts',
                'per_level_counts', 'pool_box_max_abs_error', 'first_image_identity_checked', 'pool_cutoff_ties', 'execution')} for row in rows])
        write_json(args.output / 'report.json', report)
        torch.save(dict(initialization=metadata, images=merged), args.output / 'per_image.pt')
        print(json.dumps(dict(passed=True, candidate_counts=counts, summary=summary)), flush=True)
    dist_utils.cleanup()


if __name__ == '__main__':
    main()
