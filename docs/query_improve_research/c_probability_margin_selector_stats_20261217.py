#!/usr/bin/env python3
"""Single CPU prescreen of probability top1-minus-top2 C ranking."""
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.diagnose_c_coarse_geometry_transfer import overlaps

BASELINE = Path('/cluster/home/zzy/D-FINE/output/c_native_class_ranking_20261217/results/records.pt')
GT_CACHE = Path('/cluster/home/zzy/D-FINE/output/c_qualified_swap_oracle_retry_20261217/results/records.pt')
OUTPUT = Path(__file__).with_suffix('.json')
THRESHOLDS = {'0.3': .3, '0.5': .5, '0.75': .75}


def blank():
    return {area: dict(gt_count=0, old=dict(matched_selected=0, correct_class_matched_selected=0,
        coarse_covered=dict.fromkeys(THRESHOLDS, 0)), new=dict(matched_selected=0,
        correct_class_matched_selected=0, coarse_covered=dict.fromkeys(THRESHOLDS, 0)))
        for area in ('all', 'small')}


def describe(values):
    values = torch.cat(values).double()
    return dict(count=len(values), mean=float(values.mean()), median=float(values.quantile(.5))) if len(values) else dict(count=0, mean=None, median=None)


def add_delta(row):
    for area in ('all', 'small'):
        old, new = row[area]['old'], row[area]['new']
        row[area]['delta'] = dict(matched_selected=new['matched_selected']-old['matched_selected'],
            correct_class_matched_selected=new['correct_class_matched_selected']-old['correct_class_matched_selected'],
            coarse_covered={key: new['coarse_covered'][key]-old['coarse_covered'][key] for key in THRESHOLDS})


def main():
    torch.set_num_threads(1)
    baseline = torch.load(BASELINE, map_location='cpu', weights_only=False)['images']
    auxiliary = torch.load(GT_CACHE, map_location='cpu', weights_only=False)['images']
    if len(baseline) != 548 or set(baseline) != set(auxiliary):
        raise RuntimeError('Expected the same548 image IDs')
    overall = blank()
    classes = {str(label): dict(coverage_and_matches=blank(), old_predicted_class_selected=0,
        new_predicted_class_selected=0, removed_correct_matched=0, removed_correct_matched_small=0)
        for label in range(10)}
    exchange = {name: dict(candidates=0, matched=0, matched_small=0, correct_matched=0,
                           correct_matched_small=0, matched_iou=[], matched_small_iou=[])
                for name in ('retained', 'removed', 'added')}
    lost_correct = {area: {key: [] for key in ('probability_margin', 'max_probability', 'second_probability',
                                             'matched_coarse_iou', 'original_c_rank', 'new_margin_rank')}
                    for area in ('all', 'small')}
    for image_id in sorted(baseline):
        cached, gt_record = baseline[image_id], auxiliary[image_id]
        pool = cached['pool']
        original = cached['modes']['original']
        for a, b, label in ((pool['ids'], gt_record['pool_ids'], 'pool IDs'),
                            (pool['boxes'], gt_record['pool_boxes'], 'pool boxes'),
                            (cached['gt_boxes'], gt_record['gt_boxes'], 'GT boxes'),
                            (cached['gt_labels'], gt_record['gt_labels'], 'GT labels'),
                            (original['selected_local'], gt_record['selected_original'], 'old selected order')):
            if not torch.equal(a, b):
                raise RuntimeError(f'Cache alignment failed: {image_id}/{label}')
        logits = pool['logits']
        if logits.shape != (1200, 10) or len(pool['ids'].unique()) != 1200:
            raise RuntimeError('Expected the original unique Top1200 pool with10 classes')
        old_order = logits.amax(-1).argsort(descending=True, stable=True)
        if not torch.equal(old_order[:300], original['selected_local']):
            raise RuntimeError('Original C max-logit selection did not exactly reproduce cache')
        top2 = logits.sigmoid().topk(2, dim=-1).values
        margin = top2[:, 0] - top2[:, 1]
        new_order = margin.argsort(descending=True, stable=True)
        selected = dict(old=old_order[:300], new=new_order[:300])
        flags = {name: torch.zeros(1200, dtype=torch.bool) for name in selected}
        ranks = {name: torch.empty(1200, dtype=torch.long) for name in selected}
        for name, order in (('old', old_order), ('new', new_order)):
            flags[name][selected[name]] = True
            ranks[name][order] = torch.arange(1, 1201)
        source, destination = cached['matched_pool_local'], cached['matched_gt']
        if source.unique().numel() != len(source) or destination.unique().numel() != len(destination):
            raise RuntimeError('Original pool matching must be one-to-one')
        labels, small = cached['gt_labels'], gt_record['gt_small']
        prediction = logits.argmax(-1)
        correct = prediction[source] == labels[destination]
        iou = overlaps(pool['boxes'], gt_record['gt_xyxy'])
        matched_iou = iou[source, destination]
        coverage = {name: iou[local].amax(0) for name, local in selected.items()}
        for class_label in (None, *range(10)):
            result = overall if class_label is None else classes[str(class_label)]['coverage_and_matches']
            class_mask = torch.ones_like(small) if class_label is None else labels == class_label
            for area, area_mask in (('all', torch.ones_like(small)), ('small', small)):
                subset = class_mask & area_mask
                result[area]['gt_count'] += int(subset.sum())
                for name in selected:
                    chosen_positive = flags[name][source] & subset[destination]
                    result[area][name]['matched_selected'] += int(chosen_positive.sum())
                    result[area][name]['correct_class_matched_selected'] += int((chosen_positive & correct).sum())
                    for key, threshold in THRESHOLDS.items():
                        result[area][name]['coarse_covered'][key] += int(((coverage[name] >= threshold) & subset).sum())
        masks = dict(retained=flags['old'] & flags['new'], removed=flags['old'] & ~flags['new'],
                     added=flags['new'] & ~flags['old'])
        for name, mask in masks.items():
            row = exchange[name]
            match_mask = mask[source]
            small_match = match_mask & small[destination]
            row['candidates'] += int(mask.sum())
            row['matched'] += int(match_mask.sum())
            row['matched_small'] += int(small_match.sum())
            row['correct_matched'] += int((match_mask & correct).sum())
            row['correct_matched_small'] += int((small_match & correct).sum())
            row['matched_iou'].append(matched_iou[match_mask])
            row['matched_small_iou'].append(matched_iou[small_match])
        removed_correct = masks['removed'][source] & correct
        for area, subset in (('all', removed_correct), ('small', removed_correct & small[destination])):
            pos = source[subset]
            values = dict(probability_margin=margin[pos], max_probability=top2[pos, 0],
                second_probability=top2[pos, 1], matched_coarse_iou=matched_iou[subset],
                original_c_rank=ranks['old'][pos], new_margin_rank=ranks['new'][pos])
            for key, value in values.items():
                lost_correct[area][key].append(value)
        for label in range(10):
            row = classes[str(label)]
            for name, local in selected.items():
                row[name+'_predicted_class_selected'] += int((prediction[local] == label).sum())
            row['removed_correct_matched'] += int((removed_correct & (labels[destination] == label)).sum())
            row['removed_correct_matched_small'] += int((removed_correct & small[destination]
                                                        & (labels[destination] == label)).sum())
    add_delta(overall)
    if overall['small']['old']['coarse_covered']['0.5'] != 19151 or overall['small']['gt_count'] != 26575:
        raise RuntimeError('Original small coverage/GT count did not reproduce prior diagnostic')
    for row in classes.values():
        add_delta(row['coverage_and_matches'])
        row['predicted_class_selected_delta'] = row['new_predicted_class_selected']-row['old_predicted_class_selected']
        for name in ('old', 'new'):
            row[name+'_predicted_class_selected_share'] = row[name+'_predicted_class_selected']/(548*300)
    for row in exchange.values():
        row['mean_per_image'] = row['candidates']/548
        row['unmatched'] = row['candidates']-row['matched']
        for key in ('matched_iou', 'matched_small_iou'):
            row[key] = describe(row[key])
    small_delta = overall['small']['delta']
    both_decline = small_delta['coarse_covered']['0.5'] < 0 and small_delta['correct_class_matched_selected'] < 0
    report = dict(images=548, cache=str(BASELINE), gt_cache=str(GT_CACHE), cache_alignment_exact=True,
        original_selection_exact=True, rule='sigmoid(C logits).topk(2).values[0] - values[1]; stable descending Top300',
        thresholds_or_coefficients_fitted=False, original_pool_logits_boxes_and_supervision_unchanged=True,
        overall=overall, exchange=exchange, removed_c_correct_matched_candidates={
            area: {key: describe(values) for key, values in group.items()} for area, group in lost_correct.items()},
        classes=classes, both_small_coarse_0_5_and_correct_matched_counts_decline=both_decline,
        recommendation='Stop this fixed configuration at the CPU prescreen; AP decline is not established.' if both_decline else
                       'CPU prescreen does not trigger the two-decline stop rule; any AP claim requires a new full forward.',
        interpretation='Fixed original pool Hungarian matches and perGT coarse geometry only; coarse coverage is not '
                       'one-to-one recall. Predicted-class shares and perclass counts are diagnostic, not quotas. '
                       'C can still correct native classes. No old final predictions were reused for the new selection.')
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps(dict(overall=overall, exchange=exchange,
        removed_c_correct_matched_candidates=report['removed_c_correct_matched_candidates'],
        both_small_diagnostics_decline=both_decline, recommendation=report['recommendation']), indent=2))


if __name__ == '__main__':
    main()
