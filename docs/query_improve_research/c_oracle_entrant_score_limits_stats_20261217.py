#!/usr/bin/env python3
"""CPU-only mutually exclusive limits of actual qualified-oracle entrants."""
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.diagnose_c_coarse_geometry_transfer import overlaps

ORACLE = Path('/cluster/home/zzy/D-FINE/output/c_qualified_swap_oracle_retry_20261217/results/records.pt')
BASELINE = Path('/cluster/home/zzy/D-FINE/output/c_native_class_ranking_20261217/results/records.pt')
OUTPUT = Path(__file__).with_suffix('.json')
LIMITS = ('own_iou_below_0_5', 'global_top300', 'per_class100', 'effective')


def describe(values):
    values = values.double()
    return dict(mean=float(values.mean()), median=float(values.quantile(.5))) if len(values) else dict(mean=None, median=None)


def summarize(rows, mask):
    count = int(mask.sum())
    result = dict(count=count, own_iou=describe(rows['iou'][mask]), c_original_rank=describe(rows['c_rank'][mask]))
    for prefix in ('base', 'corrected', 'final'):
        values = dict(gt_probability=describe(rows[prefix+'_gt_probability'][mask]),
                      gt_argmax_correct=int(rows[prefix+'_correct'][mask].sum()),
                      gt_argmax_correct_fraction=float(rows[prefix+'_correct'][mask].double().mean()) if count else None)
        if prefix != 'final':
            values.update(max_probability=describe(rows[prefix+'_max_probability'][mask]),
                          class_margin=describe(rows[prefix+'_margin'][mask]))
        else:
            values.update(gt_class_global_rank=describe(rows['final_rank'][mask]),
                          rank_gap_above_300=describe(rows['final_rank'][mask]-300),
                          cutoff_probability_minus_gt_probability=describe(rows['final_cutoff_gap'][mask]))
        result[prefix] = values
    return result


def main():
    torch.set_num_threads(1)
    oracle = torch.load(ORACLE, map_location='cpu', weights_only=False)['images']
    baseline = torch.load(BASELINE, map_location='cpu', weights_only=False)['images']
    if len(oracle) != 548 or set(oracle) != set(baseline):
        raise RuntimeError('Expected the same548 images')
    chunks, highest_per_image = [], []
    offset = 0
    for image_id in sorted(oracle):
        record, cached = oracle[image_id], baseline[image_id]
        original = cached['modes']['original']
        for a, b, label in ((record['pool_ids'], cached['pool']['ids'], 'pool ids'),
                            (record['pool_boxes'], cached['pool']['boxes'], 'pool boxes'),
                            (record['selected_original'], original['selected_local'], 'selected order'),
                            (record['gt_boxes'], cached['gt_boxes'], 'GT boxes'),
                            (record['gt_labels'], cached['gt_labels'], 'GT labels')):
            if not torch.equal(a, b):
                raise RuntimeError(f'Cache alignment failed: {image_id}/{label}')
        for key in ('pred_boxes', 'pred_logits'):
            if not torch.equal(record['final']['original'][key], original[key]):
                raise RuntimeError(f'Original final mismatch: {image_id}/{key}')
        swap = record['swaps']
        slots, positive, gt = swap['slots'], swap['positive_pool'], swap['gt_indices']
        if (not torch.equal(record['selected_oracle'][slots], positive)
                or not torch.equal(record['selected_original'][slots], swap['negative_pool'])):
            raise RuntimeError('Swap identities do not agree with actual slots')
        mapping = torch.full((1200,), -1, dtype=torch.long)
        mapping[cached['matched_pool_local']] = cached['matched_gt']
        if not torch.equal(mapping[positive], gt):
            raise RuntimeError('Oracle entrant GT does not match original pool Hungarian correspondence')
        if not len(slots):
            continue
        labels = record['gt_labels'][gt]
        c_scores = cached['pool']['logits'].amax(-1)
        c_ranks = torch.empty_like(c_scores, dtype=torch.long)
        c_ranks[c_scores.argsort(descending=True, stable=True)] = torch.arange(1, 1201)
        highest_per_image.append(offset + int(c_scores[positive].argmax()))
        offset += len(slots)
        final = record['final']['oracle']
        logits = final['pred_logits']
        probabilities = logits.sigmoid()
        classes = logits.shape[-1]
        top = final['top300_indices']
        capped = torch.zeros_like(top, dtype=torch.bool)
        for label in (top % classes).unique():
            capped[torch.where(top % classes == label)[0][:100]] = True
        identity = slots * classes + labels
        in_global, in_capped = torch.isin(identity, top), torch.isin(identity, top[capped])
        iou = overlaps(final['pred_boxes'][slots], record['gt_xyxy'])[torch.arange(len(slots)), gt]
        limitation = torch.where(iou < .5, 0, torch.where(~in_global, 1, torch.where(~in_capped, 2, 3)))
        final_ranks = torch.empty(logits.numel(), dtype=torch.long)
        final_ranks[probabilities.flatten().argsort(descending=True, stable=True)] = torch.arange(1, logits.numel()+1)
        values = dict(small=record['gt_small'][gt], label=labels, iou=iou, limitation=limitation,
                      c_rank=c_ranks[positive], final_gt_probability=probabilities[slots, labels],
                      final_correct=logits[slots].argmax(-1) == labels, final_rank=final_ranks[identity],
                      final_cutoff_gap=probabilities.flatten()[top[-1]]-probabilities[slots, labels])
        for prefix, key in (('base', 'base_logits'), ('corrected', 'logits')):
            current = cached['pool'][key][positive]
            first_two = current.topk(2, dim=-1).values
            values.update({prefix+'_gt_probability': current.sigmoid()[torch.arange(len(slots)), labels],
                           prefix+'_max_probability': current.amax(-1).sigmoid(),
                           prefix+'_margin': first_two[:, 0]-first_two[:, 1],
                           prefix+'_correct': current.argmax(-1) == labels})
        chunks.append(values)
    rows = {key: torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]}
    if len(rows['small']) != 696 or int(rows['small'].sum()) != 587:
        raise RuntimeError('Expected696 all and587 small entrants')
    highest_mask = torch.zeros(696, dtype=torch.bool)
    highest_mask[highest_per_image] = True
    summary = {}
    for area, subset in (('all', torch.ones_like(rows['small'])), ('small', rows['small'])):
        count = int(subset.sum())
        stages = {name: summarize(rows, subset & (rows['limitation'] == index)) for index, name in enumerate(LIMITS)}
        for stage in stages.values():
            stage['fraction_of_entrants'] = stage['count']/count
        global_fail = subset & (rows['limitation'] == 1)
        highest = subset & highest_mask
        highest_count = int(highest.sum())
        cap_labels = rows['label'][subset & (rows['limitation'] == 2)]
        summary[area] = dict(entrants=count, first_limit=stages,
            geometry_pass_global_fail_by_final_argmax={
                'correct': summarize(rows, global_fail & rows['final_correct']),
                'wrong': summarize(rows, global_fail & ~rows['final_correct'])},
            per_class_cap_gt_label_counts={str(int(label)): int((cap_labels == label).sum()) for label in cap_labels.unique()},
            per_image_highest_original_c_score=dict(count=highest_count,
                effective=int((highest & (rows['limitation'] == 3)).sum()),
                effective_fraction=float((rows['limitation'][highest] == 3).double().mean()) if highest_count else None,
                first_limit_counts={name: int((highest & (rows['limitation'] == index)).sum())
                                    for index, name in enumerate(LIMITS)}))
    report = dict(images=548, oracle_cache=str(ORACLE), baseline_cache=str(BASELINE),
        cache_alignment_exact=True, summary=summary,
        definitions=dict(first_limit='Mutually exclusive in order: IoU<.5, globalTop300 rejection, perclass100 rejection, effective.',
            c_margin='Largest minus second-largest original logit within that candidate; no score calibration fitted.',
            membership='Saved native GPU class-query Top300, followed by first100 entries per class.',
            rank='Stable descending sigmoid-score order on cached tensors; not used instead of saved GPU membership.',
            per_image_subset='Highest original corrected-C max logit among oracle entrants, chosen before size filtering; '
                             'observed under multi-swap forward, not a single-probe causal result.'),
        limitations='Descriptive correlations only. No selector fitted from validation outcomes; no attribution to LQE '
                    'or the classification head. Per-class cap counts identify the applied limit, not frequency bias. '
                    'The five failed confirmations in64 training images do not establish full-data failure.')
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    compact = {area: dict(entrants=row['entrants'],
        first_limits={name: value['count'] for name, value in row['first_limit'].items()},
        geometry_pass_global_fail_by_final_argmax=row['geometry_pass_global_fail_by_final_argmax'],
        per_class_cap_gt_label_counts=row['per_class_cap_gt_label_counts'],
        per_image_highest_original_c_score=row['per_image_highest_original_c_score']) for area, row in summary.items()}
    print(json.dumps(compact, indent=2))


if __name__ == '__main__':
    main()
