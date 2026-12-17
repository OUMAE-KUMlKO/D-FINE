#!/usr/bin/env python3
"""CPU-only fixed-pool-matching gaps, conditioned on actual final GT coverage."""
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.diagnose_c_coarse_geometry_transfer import coverage_masks, overlaps

MATCH_CACHE = Path('/cluster/home/zzy/D-FINE/output/c_native_class_ranking_20261217/results/records.pt')
FINAL_CACHE = Path('/cluster/home/zzy/D-FINE/output/c_coarse_geometry_transfer_retry_20261217/results/records.pt')
OUTPUT = Path(__file__).with_suffix('.json')


def distribution(values):
    if not values.numel():
        return dict(mean=None, median=None, p90=None)
    values = values.double()
    return dict(mean=float(values.mean()), median=float(values.quantile(.5)),
                p90=float(values.quantile(.9)))


def candidate_statistics(rows, mask):
    iou = rows['iou'][mask]
    correct = rows['class_correct'][mask]
    good = (iou >= .5) & correct
    return dict(count=len(iou), coarse_iou=distribution(iou),
        coarse_iou_ge_0_5=int((iou >= .5).sum()), coarse_iou_ge_0_75=int((iou >= .75).sum()),
        c_class_correct=int(correct.sum()), c_class_correct_rate=float(correct.float().mean()) if len(iou) else None,
        c_gt_sigmoid_mean=float(rows['gt_probability'][mask].mean()) if len(iou) else None,
        c_max_sigmoid_mean=float(rows['max_probability'][mask].mean()) if len(iou) else None,
        rank_gap_below_300=distribution(rows['rank_gap'][mask]),
        max_logit_gap_below_cutoff=distribution(rows['score_gap'][mask]),
        coarse_iou_ge_0_5_and_c_class_correct=int(good.sum()),
        good_geometry_and_class_rank_gap=distribution(rows['rank_gap'][mask][good]))


def main():
    torch.set_num_threads(1)
    baseline = torch.load(MATCH_CACHE, map_location='cpu', weights_only=False)['images']
    transfer = torch.load(FINAL_CACHE, map_location='cpu', weights_only=False)['images']
    if set(baseline) != set(transfer) or len(baseline) != 548:
        raise RuntimeError('Expected identical548 image IDs')
    rows = {name: [] for name in ('small', 'iou', 'class_correct', 'gt_probability', 'max_probability',
                                  'rank_gap', 'score_gap', 'geometry_0.5', 'geometry_0.75',
                                  'top300_per_class100_0.5', 'top300_per_class100_0.75')}
    totals = {area: dict(gt=0, pool_matched=0, final_uncovered={}) for area in ('all', 'small')}
    for image_id in sorted(baseline):
        cached, actual = baseline[image_id], transfer[image_id]
        pool, original = cached['pool'], cached['modes']['original']
        for a, b, label in ((pool['ids'], actual['pool_ids'], 'pool ids'),
                            (pool['boxes'], actual['coarse_boxes_original'], 'pool boxes'),
                            (original['selected_local'], actual['selected_local'], 'selected local'),
                            (original['selected_ids'], actual['selected_ids'], 'selected ids'),
                            (cached['gt_boxes'], actual['gt_boxes'], 'GT boxes'),
                            (cached['gt_labels'], actual['gt_labels'], 'GT labels')):
            if not torch.equal(a, b):
                raise RuntimeError(f'Cache alignment failed: {image_id}/{label}')
        for key in ('pred_boxes', 'pred_logits'):
            if not torch.equal(original[key], actual['final']['original'][key]):
                raise RuntimeError(f'Original final predictions changed: {image_id}/{key}')
        source, destination = cached['matched_pool_local'], cached['matched_gt']
        if len(source.unique()) != len(source) or len(destination.unique()) != len(destination):
            raise RuntimeError('Original pool Hungarian matching must be one-to-one')
        selected = torch.zeros(1200, dtype=torch.bool)
        selected[original['selected_local']] = True
        positive, gt_index = source[~selected[source]], destination[~selected[source]]
        scores = pool['logits'].amax(-1)
        order = scores.argsort(descending=True, stable=True)
        if not torch.equal(order[:300], original['selected_local']):
            raise RuntimeError('Expected unchanged C max-logit Top300 ranking')
        ranks = torch.empty(1200, dtype=torch.long)
        ranks[order] = torch.arange(1, 1201)
        coverage = coverage_masks(original['pred_boxes'], original['pred_logits'], actual['gt_xyxy'],
                                  actual['gt_labels'], top_indices=actual['final']['original']['top300_indices'])
        candidate_iou = overlaps(pool['boxes'][positive], actual['gt_xyxy'])[torch.arange(len(positive)), gt_index]
        gt_labels = cached['gt_labels'][gt_index]
        logits = pool['logits'][positive]
        rows['small'].append(actual['gt_small'][gt_index])
        rows['iou'].append(candidate_iou)
        rows['class_correct'].append(logits.argmax(-1) == gt_labels)
        rows['gt_probability'].append(logits.sigmoid()[torch.arange(len(positive)), gt_labels])
        rows['max_probability'].append(scores[positive].sigmoid())
        rows['rank_gap'].append(ranks[positive] - 300)
        rows['score_gap'].append(scores[order[299]] - scores[positive])
        for kind in ('geometry', 'top300_per_class100'):
            for threshold in ('0.5', '0.75'):
                key = kind+'_'+threshold
                rows[key].append(coverage[kind][threshold][gt_index])
                for area, subset in (('all', torch.ones_like(actual['gt_small'])), ('small', actual['gt_small'])):
                    total = totals[area]['final_uncovered']
                    total[key] = total.get(key, 0) + int((~coverage[kind][threshold] & subset).sum())
        for area, subset in (('all', torch.ones_like(actual['gt_small'])), ('small', actual['gt_small'])):
            totals[area]['gt'] += int(subset.sum())
            totals[area]['pool_matched'] += int(subset[destination].sum())
    rows = {key: torch.cat(value) for key, value in rows.items()}
    summary = {}
    for area, subset in (('all', torch.ones_like(rows['small'])), ('small', rows['small'])):
        count = int(subset.sum())
        result = dict(totals[area], unselected_pool_matched_gt=count,
                      unselected_fraction_of_pool_matched=count/totals[area]['pool_matched'],
                      all_unselected_candidates=candidate_statistics(rows, subset), coverage={})
        for kind in ('geometry', 'top300_per_class100'):
            result['coverage'][kind] = {}
            for threshold in ('0.5', '0.75'):
                key = kind+'_'+threshold
                covered = int((rows[key] & subset).sum())
                result['coverage'][kind][threshold] = dict(covered=covered, uncovered=count-covered,
                    covered_fraction=covered/count if count else None,
                    fraction_of_all_final_misses=(count-covered)/totals[area]['final_uncovered'][key],
                    uncovered_candidates=candidate_statistics(rows, subset & ~rows[key]))
        summary[area] = result
    report = dict(images=548, matching_cache=str(MATCH_CACHE), final_cache=str(FINAL_CACHE),
        candidate_identity_and_original_predictions_exact=True,
        correspondence='Original C pool Hungarian matching, unique candidate and GT; unselected means absent from actual C Top300.',
        coverage='Any original final selected query can cover the GT; no one-to-one final matching. '
                 'GT-class coverage uses actual global(class,query)Top300 then per-class100. Small uses original annotation area.',
        score_gap='Actual original C max logit cutoff minus candidate max logit; rank gap=1-based C rank minus300.',
        limitation='Unselected candidate final utility is unobserved. Good coarse IoU/class does not prove recovery '
                   'or a beneficial query replacement. Missing coverage is not COCO AP.', summary=summary)
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
