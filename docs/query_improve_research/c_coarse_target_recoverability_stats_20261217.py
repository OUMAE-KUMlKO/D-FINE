#!/usr/bin/env python3
"""CPU-only conditional analysis of original-C selected, pool-matched candidates."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch


def xyxy(boxes):
    return torch.cat((boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2), -1)


def aligned_iou(first, second):
    intersection = (torch.minimum(first[:, 2:], second[:, 2:])
                    - torch.maximum(first[:, :2], second[:, :2])).clamp(min=0).prod(-1)
    union = ((first[:, 2:] - first[:, :2]).clamp(min=0).prod(-1)
             + (second[:, 2:] - second[:, :2]).clamp(min=0).prod(-1) - intersection)
    return intersection / union.clamp(min=1e-12)


def summarize(data, mask):
    n = int(mask.sum())
    if not n:
        return dict(count=0)
    result = dict(count=n)
    for key in ('coarse_iou', 'final_iou', 'base_gt_probability', 'c_gt_probability',
                'final_gt_probability', 'base_correct', 'c_correct', 'final_correct',
                'final_gt_in_top300', 'c_probability_above_coarse_iou',
                'vfl_suppresses_positive', 'vfl_positive_gradient', 'vfl_positive_gradient_abs'):
        result[key + '_mean'] = float(data[key][mask].double().mean())
    result['final_correct_count'] = int(data['final_correct'][mask].sum())
    result['vfl_suppresses_positive_count'] = int(data['vfl_suppresses_positive'][mask].sum())
    result['zero_coarse_iou_count'] = int((data['coarse_iou'][mask] == 0).sum())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, default=Path(
        '/cluster/home/zzy/D-FINE/output/c_native_class_ranking_20261217/results/records.pt'))
    parser.add_argument('--annotations', type=Path, default=Path(
        '/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_wide_ap30.5270_39ms_20261209/annotations/val.json'))
    parser.add_argument('--output', type=Path, default=Path(__file__).with_suffix('.json'))
    args = parser.parse_args()
    source = torch.load(args.records, map_location='cpu', weights_only=False)
    annotations = json.loads(args.annotations.read_text())
    images = {item['id']: item for item in annotations['images']}
    by_image = defaultdict(list)
    for annotation in annotations['annotations']:
        if not annotation.get('iscrowd', 0):
            by_image[annotation['image_id']].append(annotation)
    columns = defaultdict(list)
    full_pool_matches = selected_matches = 0
    max_gt_alignment_error = 0.
    for image_id, record in source['images'].items():
        image, rows = images[image_id], by_image[image_id]
        boxes = torch.tensor([a['bbox'] for a in rows], dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        boxes[:, 0::2].clamp_(0, image['width'])
        boxes[:, 1::2].clamp_(0, image['height'])
        keep = (boxes[:, 2:] > boxes[:, :2]).all(-1)
        boxes = boxes[keep]
        labels = torch.tensor([a['category_id'] for a in rows])[keep]
        area = torch.tensor([a['area'] for a in rows], dtype=torch.float32)[keep]
        expected_gt = torch.cat(((boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]), -1)
        expected_gt /= expected_gt.new_tensor([image['width'], image['height']] * 2)
        if not torch.equal(labels, record['gt_labels']) or not torch.allclose(
                expected_gt, record['gt_boxes'], atol=2e-6, rtol=1e-5):
            raise RuntimeError(f'Original annotation/GT-order alignment failed for image {image_id}')
        if len(labels):
            max_gt_alignment_error = max(max_gt_alignment_error,
                                         float((expected_gt - record['gt_boxes']).abs().max()))
        pool, original = record['pool'], record['modes']['original']
        ids, local = pool['ids'], original['selected_local']
        if not torch.equal(ids[local], original['selected_ids']):
            raise RuntimeError('Original query positions must match encoder candidate identities')
        positions = torch.full((len(ids),), -1, dtype=torch.long)
        positions[local] = torch.arange(len(local))
        src, dst = record['matched_pool_local'], record['matched_gt']
        full_pool_matches += len(src)
        included = positions[src] >= 0
        src, dst = src[included], dst[included]
        query = positions[src]
        if not torch.equal(ids[src], original['selected_ids'][query]):
            raise RuntimeError('Candidate-ID join failed')
        selected_matches += len(src)
        labels = record['gt_labels'][dst]
        gt = xyxy(record['gt_boxes'][dst])
        coarse_iou = aligned_iou(xyxy(pool['boxes'][src]), gt)
        final_iou = aligned_iou(xyxy(original['pred_boxes'][query]), gt)
        logits = {name: value for name, value in (
            ('base', pool['base_logits'][src]), ('c', pool['logits'][src]),
            ('final', original['pred_logits'][query]))}
        top = original['pred_logits'].sigmoid().flatten().topk(300).indices
        allowed = torch.zeros_like(original['pred_logits'], dtype=torch.bool).flatten()
        allowed[top] = True
        row = dict(area=area[dst], coarse_iou=coarse_iou, final_iou=final_iou,
                   final_gt_in_top300=allowed.reshape_as(original['pred_logits'])[query, labels])
        for name, scores in logits.items():
            row[name + '_gt_probability'] = scores.sigmoid().gather(-1, labels[:, None]).squeeze(-1)
            row[name + '_correct'] = scores.argmax(-1) == labels
        probability = row['c_gt_probability']
        gradient = coarse_iou * (probability - coarse_iou)
        row.update(c_probability_above_coarse_iou=probability > coarse_iou,
                   vfl_suppresses_positive=gradient > 0, vfl_positive_gradient=gradient,
                   vfl_positive_gradient_abs=gradient.abs())
        for key, value in row.items():
            if not bool(torch.isfinite(value).all()):
                raise RuntimeError(f'Nonfinite cached statistic: {key}')
            columns[key].append(value)
    data = {key: torch.cat(value) for key, value in columns.items()}
    poor = data['coarse_iou'] < .5
    recovered50, recovered75 = data['final_iou'] >= .5, data['final_iou'] >= .75
    correct = data['final_correct']
    sizes = dict(all=torch.ones_like(poor), small=data['area'] < 1024,
                 medium=(data['area'] >= 1024) & (data['area'] < 9216), large=data['area'] >= 9216,
                 non_small=data['area'] >= 1024)
    groups = dict(all=torch.ones_like(poor), coarse_below_05=poor,
        poor_recovered_05=poor & recovered50, poor_recovered_075=poor & recovered75,
        poor_recovered_05_correct=poor & recovered50 & correct,
        poor_recovered_075_correct=poor & recovered75 & correct,
        poor_unrecovered_05=poor & ~recovered50,
        poor_not_final_success=poor & ~(recovered50 & correct),
        initially_good_and_final_good=~poor & recovered50,
        initially_good_final_below_05=~poor & ~recovered50)
    summary = {size: {name: summarize(data, size_mask & group) for name, group in groups.items()}
               for size, size_mask in sizes.items()}
    report = dict(records=str(args.records), annotations=str(args.annotations),
        initialization=source['initialization'], images=len(source['images']),
        original_pool_matches=full_pool_matches, selected_pool_matches=selected_matches,
        gt_alignment_max_abs_error=max_gt_alignment_error, summary=summary,
        methodology=dict(mode='original only', mapping='fixed original C-pool Hungarian; join by encoder candidate ID',
            size='original annotation area: small<1024, medium[1024,9216), large>=9216',
            gradient='positive-class VFL derivative before loss weight/normalization: q*(sigmoid(logit)-q)',
            suppression='strict positive derivative; q=0 gives zero gradient even when p>q',
            final_gt_in_top300='class-query pair survives native flattened Top300; not COCO matching',
            limitations='Conditional on selected and pool-matched candidates; no claims about unselected recovery, G5-only causality, AP, or one-hot training benefits'))
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(dict(images=report['images'], selected_pool_matches=selected_matches,
                         gt_alignment_max_abs_error=max_gt_alignment_error, output=str(args.output)),
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
