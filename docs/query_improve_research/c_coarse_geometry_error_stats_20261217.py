#!/usr/bin/env python3
"""CPU-only GT-oracle geometry decomposition for small GT missed by all native proposals."""
import argparse
import json
from pathlib import Path

import torch


def xyxy(boxes):
    return torch.cat((boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2), -1)


def well_formed(boxes):
    return torch.isfinite(boxes).all(-1) & (boxes[:, 2:] > boxes[:, :2]).all(-1)


def pairwise_iou(first, second):
    intersection = (torch.minimum(first[:, None, 2:], second[None, :, 2:])
                    - torch.maximum(first[:, None, :2], second[None, :, :2])).clamp(min=0).prod(-1)
    union = ((first[:, 2:] - first[:, :2]).prod(-1)[:, None]
             + (second[:, 2:] - second[:, :2]).prod(-1)[None] - intersection)
    return intersection / union


def error_stats(values):
    absolute = values.abs()
    return dict(signed_mean=float(values.mean()), absolute_mean=float(absolute.mean()),
                absolute_median=float(torch.quantile(absolute, .5)),
                absolute_p90=float(torch.quantile(absolute, .9)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path(
        '/cluster/home/zzy/D-FINE/output/c_encoder_pool_ceiling_20261217/results/per_image.pt'))
    parser.add_argument('--output', type=Path, default=Path(__file__).with_suffix('.json'))
    args = parser.parse_args()
    cache = torch.load(args.cache, map_location='cpu', weights_only=False)
    chosen, targets, identities = [], [], []
    counts = dict(cohort_gt=0, invalid_gt=0, no_valid_pool_candidate=0, invalid_pool_candidates=0)
    max_pool_iou_error = 0.
    for image_id, record in cache['images'].items():
        gt_index = (record['small'] & (record['best_iou']['full'] < .5)).nonzero(as_tuple=True)[0]
        counts['cohort_gt'] += len(gt_index)
        if not len(gt_index):
            continue
        proposal = record['proposals']
        pool_ids = proposal['pool_ids']
        # Choose the fixed candidate using the cached diagnostic's FP32 normalized arithmetic.
        boxes = xyxy(proposal['boxes'][pool_ids])
        valid = proposal['valid'][pool_ids] & well_formed(boxes)
        counts['invalid_pool_candidates'] += int((~valid).sum())
        gt = xyxy(record['gt_boxes'][gt_index])
        valid_gt = well_formed(gt)
        counts['invalid_gt'] += int((~valid_gt).sum())
        gt_index, gt = gt_index[valid_gt], gt[valid_gt]
        if not bool(valid.any()):
            counts['no_valid_pool_candidate'] += len(gt)
            continue
        valid_pool_ids, boxes = pool_ids[valid], boxes[valid]
        ious = pairwise_iou(boxes, gt)
        maximum, best = ious.max(0)
        error = float((maximum - record['best_iou']['pool'][gt_index].double()).abs().max())
        max_pool_iou_error = max(max_pool_iou_error, error)
        if error > 1e-5 or bool((maximum >= .5).any()):
            raise RuntimeError(f'Cached geometry mismatch: image={image_id}, max_error={error}, '
                               f'max_iou={float(maximum.max())}')
        chosen.append(boxes[best].double() * 640)
        targets.append(gt.double() * 640)
        identities.extend(dict(image_id=int(image_id), gt_index=int(index), candidate_id=int(candidate))
                          for index, candidate in zip(gt_index, valid_pool_ids[best]))
    if not chosen:
        raise RuntimeError('No valid matched geometry exists for this diagnostic cohort')
    original, gt = torch.cat(chosen), torch.cat(targets)
    center, gt_center = (original[:, :2] + original[:, 2:]) / 2, (gt[:, :2] + gt[:, 2:]) / 2
    size, gt_size = original[:, 2:] - original[:, :2], gt[:, 2:] - gt[:, :2]
    cases = dict(original=original,
        center_only=torch.cat((gt_center - size / 2, gt_center + size / 2), -1),
        size_only=torch.cat((center - gt_size / 2, center + gt_size / 2), -1),
        edges_max4=original + (gt - original).clamp(min=-4, max=4))
    oracle_stats, per_case_ious = {}, {}
    for name, boxes in cases.items():
        valid = well_formed(boxes) & well_formed(gt)
        values = torch.full((len(boxes),), torch.nan, dtype=torch.float64)
        values[valid] = pairwise_iou(boxes[valid], gt[valid]).diag()
        recovered = valid & (values >= .5)
        oracle_stats[name] = dict(count=len(boxes), valid_count=int(valid.sum()),
            invalid_count=int((~valid).sum()), recovered_iou05=int(recovered.sum()),
            recovered_fraction_all_cases=float(recovered.double().mean()),
            mean_iou_valid=float(values[valid].mean()) if bool(valid.any()) else None)
        per_case_ious[name] = values
    edge_errors = original - gt
    within = (edge_errors.abs() <= 4).all(-1)
    center_error, size_error, ratios = center - gt_center, size - gt_size, size / gt_size
    edge_stats = {name: error_stats(edge_errors[:, index])
                  for name, index in (('left', 0), ('right', 2), ('top', 1), ('bottom', 3))}
    per_gt = []
    for index, identity in enumerate(identities):
        per_gt.append(dict(identity, original_xyxy_pixels=original[index].tolist(), gt_xyxy_pixels=gt[index].tolist(),
            ious={name: float(value[index]) if bool(torch.isfinite(value[index])) else None
                  for name, value in per_case_ious.items()}))
    result = dict(cache=str(args.cache), images=len(cache['images']), counts=counts,
        analyzed_gt=len(original), unique_image_candidate_pairs=len({(row['image_id'], row['candidate_id']) for row in identities}),
        max_cached_pool_iou_difference=max_pool_iou_error,
        center_error_pixels={name: error_stats(center_error[:, index]) for index, name in enumerate(('x', 'y'))},
        size_error_pixels={name: error_stats(size_error[:, index]) for index, name in enumerate(('width', 'height'))},
        size_ratio_pred_over_gt={name: dict(mean=float(ratios[:, index].mean()),
            median=float(torch.quantile(ratios[:, index], .5)), p90=float(torch.quantile(ratios[:, index], .9)))
            for index, name in enumerate(('width', 'height'))},
        edge_error_pixels=edge_stats, all_four_edges_within4=dict(count=int(within.sum()), fraction=float(within.double().mean())),
        oracles=oracle_stats, per_gt=per_gt,
        methodology=dict(cohort='small GT with cached full valid native proposal maxIoU<0.5',
            candidate='Fixed highest-IoU valid original-pool candidate per GT using cached FP32 normalized arithmetic; ties follow original pool order; candidates may be reused',
            coordinates='Natural XYXY in fixed640 input pixels; no clipping to image bounds',
            invalid='Nonfinite or nonpositive/reversed extents are invalid; no box clamp or silent geometry repair',
            mean='IoU means use valid cases, with invalid counts explicit; recovery denominator includes all analyzed cases',
            scope='GT-dependent geometry oracle, not Hungarian matching, deployment selection, learnability, or final AP'))
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({key: result[key] for key in ('counts', 'analyzed_gt', 'unique_image_candidate_pairs',
        'max_cached_pool_iou_difference', 'center_error_pixels', 'size_error_pixels', 'size_ratio_pred_over_gt',
        'edge_error_pixels', 'all_four_edges_within4', 'oracles')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
