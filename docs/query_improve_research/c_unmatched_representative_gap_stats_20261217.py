#!/usr/bin/env python3
"""CPU cache check for unselected/unmatched C representatives; no new selector."""
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.diagnose_c_coarse_geometry_transfer import coverage_masks, overlaps
from c_unselected_positive_gap_stats_20261217 import distribution

BASELINE = Path('/cluster/home/zzy/D-FINE/output/c_native_class_ranking_20261217/results/records.pt')
GT_CACHE = Path('/cluster/home/zzy/D-FINE/output/c_qualified_swap_oracle_retry_20261217/results/records.pt')
OUTPUT = Path(__file__).with_suffix('.json')


def concatenate(rows):
    return {key: torch.cat([row[key] for row in rows]) for key in rows[0]}


def original_statistics(gt, mask):
    return dict(unique_gt_count=int(mask.sum()),
        matched_selected=int(gt['matched_selected'][mask].sum()),
        matched_class_correct=int(gt['matched_correct'][mask].sum()),
        matched_iou=distribution(gt['matched_iou'][mask]),
        matched_gt_probability=distribution(gt['matched_pgt'][mask]),
        matched_c_rank=distribution(gt['matched_rank'][mask]))


def candidate_statistics(rows, mask):
    return dict(candidate_count=int(mask.sum()),
        selected=int(rows['selected'][mask].sum()),
        c_class_correct=int(rows['correct'][mask].sum()),
        iou=distribution(rows['iou'][mask]),
        gt_probability=distribution(rows['pgt'][mask]),
        c_rank=distribution(rows['rank'][mask]),
        iou_difference_vs_matched=distribution(rows['iou_delta'][mask]),
        gt_probability_difference_vs_matched=distribution(rows['pgt_delta'][mask]),
        rank_difference_vs_matched=distribution(rows['rank_delta'][mask]),
        gt_class_negative_gradient=distribution(rows['negative_gradient'][mask]),
        gt_class_negative_gradient_l1=float(rows['negative_gradient'][mask].sum()))


def main():
    torch.set_num_threads(1)
    baseline = torch.load(BASELINE, map_location='cpu', weights_only=False)['images']
    annotations = torch.load(GT_CACHE, map_location='cpu', weights_only=False)['images']
    assert set(baseline) == set(annotations) and len(baseline) == 548
    gt_rows, candidate_rows, per_image = [], [], {}
    tied_geometry_candidates = 0
    for image_id in sorted(baseline):
        record, reference = baseline[image_id], annotations[image_id]
        pool, original = record['pool'], record['modes']['original']
        for left, right, name in (
            (pool['ids'], reference['pool_ids'], 'pool ids'),
            (pool['boxes'], reference['pool_boxes'], 'pool boxes'),
            (record['gt_boxes'], reference['gt_boxes'], 'GT boxes'),
            (record['gt_labels'], reference['gt_labels'], 'GT labels'),
            (original['selected_local'], reference['selected_original'], 'selected order'),
            (original['pred_boxes'], reference['final']['original']['pred_boxes'], 'final boxes'),
            (original['pred_logits'], reference['final']['original']['pred_logits'], 'final logits'),
            (original['selected_ids'], pool['ids'][reference['selected_original']], 'selected identity')):
            assert torch.equal(left, right), (image_id, name)
        logits = pool['logits']
        assert logits.shape == (1200, 10) and pool['ids'].unique().numel() == 1200
        scores = logits.amax(-1)
        order = scores.argsort(descending=True, stable=True)
        assert torch.equal(order[:300], original['selected_local']), image_id
        rank = torch.empty(1200, dtype=torch.long)
        rank[order] = torch.arange(1, 1201)
        selected = torch.zeros(1200, dtype=torch.bool)
        selected[original['selected_local']] = True
        assert int(selected.sum()) == 300
        source, destination = record['matched_pool_local'], record['matched_gt']
        gt_count = len(record['gt_labels'])
        assert source.unique().numel() == source.numel()
        assert torch.equal(destination.sort().values, torch.arange(gt_count))
        matched = torch.zeros(1200, dtype=torch.bool)
        matched[source] = True
        matched_for_gt = torch.empty(gt_count, dtype=torch.long)
        matched_for_gt[destination] = source
        iou = overlaps(pool['boxes'], reference['gt_xyxy'])
        best_iou, owner = iou.max(-1)
        probability = logits.sigmoid()
        prediction = logits.argmax(-1)
        gt_ids = torch.arange(gt_count)
        gt_labels = record['gt_labels']
        matched_iou = iou[matched_for_gt, gt_ids]
        matched_pgt = probability[matched_for_gt, gt_labels]
        matched_rank = rank[matched_for_gt]
        original_covered = coverage_masks(original['pred_boxes'], original['pred_logits'],
            reference['gt_xyxy'], gt_labels,
            top_indices=reference['final']['original']['top300_indices'])['top300_per_class100']['0.5']

        geometry = (~selected) & (~matched) & (best_iou >= .5)
        tied = (iou == best_iou[:, None]).sum(-1) > 1
        tied_geometry_candidates += int((geometry & tied).sum())
        core = geometry & (prediction == gt_labels[owner])
        alternatives = torch.where(core)[0]
        owners = owner[alternatives]
        alt_iou = best_iou[alternatives]
        alt_pgt = probability[alternatives, gt_labels[owners]]
        iou_delta = alt_iou-matched_iou[owners]
        pgt_delta = alt_pgt-matched_pgt[owners]
        dominant = (iou_delta >= 0) & (pgt_delta >= 0) & ((iou_delta > 0) | (pgt_delta > 0))
        assert not bool(selected[alternatives].any()) and not bool(matched[alternatives].any())
        assert alternatives.unique().numel() == alternatives.numel()
        assert torch.equal(iou[alternatives, owners], alt_iou)
        assert bool((prediction[alternatives] == gt_labels[owners]).all())
        geometry_counts = torch.bincount(owner[geometry], minlength=gt_count)
        core_counts = torch.bincount(owners, minlength=gt_count)
        dominant_counts = torch.bincount(owners[dominant], minlength=gt_count)
        assert int(core_counts.sum()) == len(alternatives)
        assert int(dominant_counts.sum()) == int(dominant.sum())
        assert bool((dominant_counts <= core_counts).all())
        gt_rows.append(dict(small=reference['gt_small'], covered=original_covered,
            geometry_count=geometry_counts, core_count=core_counts, dominant_count=dominant_counts,
            matched_selected=selected[matched_for_gt], matched_correct=prediction[matched_for_gt]==gt_labels,
            matched_iou=matched_iou, matched_pgt=matched_pgt, matched_rank=matched_rank))
        candidate_rows.append(dict(small=reference['gt_small'][owners], covered=original_covered[owners],
            dominant=dominant, selected=selected[alternatives],
            correct=prediction[alternatives]==gt_labels[owners],
            iou=alt_iou, pgt=alt_pgt, rank=rank[alternatives], iou_delta=iou_delta,
            pgt_delta=pgt_delta, rank_delta=rank[alternatives]-matched_rank[owners],
            negative_gradient=.75*alt_pgt.double().pow(3)))
        per_image[str(image_id)] = dict(
            gt_count=gt_count,
            small_missed_with_core=int(((core_counts>0)&reference['gt_small']&~original_covered).sum()),
            small_missed_with_dominant=int(((dominant_counts>0)&reference['gt_small']&~original_covered).sum()),
            small_covered_with_dominant=int(((dominant_counts>0)&reference['gt_small']&original_covered).sum()))
    gt, candidates = concatenate(gt_rows), concatenate(candidate_rows)
    assert len(gt['small']) == 38759 and int(gt['small'].sum()) == 26575
    summary = {}
    for area in ('all', 'small'):
        summary[area] = {}
        for state in ('missed', 'covered'):
            gt_mask = (gt['small'] if area=='small' else torch.ones_like(gt['small']))
            gt_mask = gt_mask & (gt['covered'] if state=='covered' else ~gt['covered'])
            candidate_mask = (candidates['small'] if area=='small' else torch.ones_like(candidates['small']))
            candidate_mask = candidate_mask & (candidates['covered'] if state=='covered' else ~candidates['covered'])
            group = dict(gt_count=int(gt_mask.sum()), original_matched=original_statistics(gt, gt_mask))
            for stage in ('geometry', 'core', 'dominant'):
                counts = gt[stage+'_count']
                stage_gt = gt_mask & (counts>0)
                entry = dict(unique_gt_count=int(stage_gt.sum()), candidate_count=int(counts[gt_mask].sum()),
                             original_matched=original_statistics(gt, stage_gt))
                if stage != 'geometry':
                    stage_candidates = candidate_mask & (candidates['dominant'] if stage=='dominant' else torch.ones_like(candidates['dominant']))
                    entry['alternatives'] = candidate_statistics(candidates, stage_candidates)
                    assert entry['candidate_count'] == entry['alternatives']['candidate_count']
                group[stage] = entry
            summary[area][state] = group
    report = dict(images=548, baseline_cache=str(BASELINE), gt_cache=str(GT_CACHE),
        all_comparable_identity_gt_selected_and_final_fields_exact=True,
        original_c_max_selection_exact=True,
        pool_fields_unavailable_in_second_cache='base_logits and logits are only in24960; no independent equality claim for these fields.',
        coverage='Original final predictions, saved native GPU global(class,query)Top300 followed by per-class100; IoU>=.5.',
        geometry='Unselected and original pool-Hungarian-unmatched candidates with max IoU>=.5. '
                 'Each candidate belongs only to its maximal-IoU GT; exact ties use the first GT index.',
        core='Geometry candidates whose C argmax class equals their owner GT class.',
        dominant='Core candidate IoU and GT sigmoid probability both>=original matched candidate, with at least one strictly greater.',
        tied_geometry_candidates=tied_geometry_candidates,
        negative_gradient='Unmatched candidate GT-class dL/dlogit=alpha*pGT**3 with alpha=.75, gamma2, detached focal weight; '
                          'positive values push this class logit down. Raw before num_boxes normalization.',
        comparison='Original matched statistics are per uniqueGT; alternatives are per candidate. C ranks are1-based stable max-logit order.',
        limitations='Higher IoU and GT probability do not imply lower Hungarian total cost (which also uses L1/GIoU), '
                    'or better final detectability. Final utility of unselected candidates is not observed here. '
                    'No positive-label expansion, selector fitting, AP inference, or parameter-gradient claim.',
        summary=summary, per_image=per_image)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    compact = {area: {state: dict(gt_count=entry['gt_count'],
        **{stage: {key:entry[stage][key] for key in ('unique_gt_count','candidate_count')}
           for stage in ('geometry','core','dominant')}) for state,entry in states.items()}
        for area,states in summary.items()}
    print(json.dumps(dict(summary=compact, tied_geometry_candidates=tied_geometry_candidates), indent=2))


if __name__ == '__main__':
    main()
