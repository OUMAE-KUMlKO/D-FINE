"""CPU counts for relaxing only the old qualified-oracle IoU/class conditions."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.c_qualified_missed_ranking import _iou

BASE = Path('/cluster/home/zzy/D-FINE/output')


def main():
    baseline = torch.load(BASE / 'c_native_class_ranking_20261217/results/records.pt',
                          map_location='cpu', weights_only=False)
    oracle = torch.load(BASE / 'c_qualified_swap_oracle_retry_20261217/results/records.pt',
                        map_location='cpu', weights_only=False)
    original, swapped = baseline['images'], oracle['images']
    assert original.keys() == swapped.keys() and len(original) == 548
    assert baseline['initialization']['expected_metrics'] == oracle['initialization']['expected_metrics']
    bins = [(0., .1, '[0,.1)'), (.1, .3, '[.1,.3)'), (.3, .5, '[.3,.5)'), (.5, 1.01, '>=.5')]
    rows = {name: {str(correct): dict(all=0, small=0) for correct in (False, True)}
            for _, _, name in bins}
    totals = dict(unselected_matched_all=0, unselected_matched_small=0,
                  original_qualified_all=0, original_qualified_small=0,
                  broadened_all=0, broadened_small=0,
                  missing_but_no_legal_out_all=0, missing_but_no_legal_out_small=0,
                  images_with_original=0, images_with_broadened=0,
                  images_out_capacity_insufficient=0)
    per_image = {}
    for image_id, record in sorted(original.items()):
        other, pool, final = swapped[image_id], record['pool'], record['modes']['original']
        for left, right in ((pool['ids'], other['pool_ids']), (pool['boxes'], other['pool_boxes']),
                            (record['gt_boxes'], other['gt_boxes']), (record['gt_labels'], other['gt_labels']),
                            (final['selected_local'], other['selected_original']),
                            (final['pred_boxes'], other['final']['original']['pred_boxes']),
                            (final['pred_logits'], other['final']['original']['pred_logits'])):
            assert torch.equal(left, right), (image_id, 'cache mismatch')
        selected = final['selected_local']
        assert torch.equal(final['selected_ids'], pool['ids'][selected])
        source, destination = record['matched_pool_local'], record['matched_gt']
        assert source.unique().numel() == len(source) and destination.unique().numel() == len(destination)
        top = other['final']['original']['top300_indices']
        query, label = top // 10, top % 10
        capped = torch.zeros_like(top, dtype=torch.bool)
        for category in range(10):
            capped[torch.where(label == category)[0][:100]] = True
        # Original qualifier arithmetic, retaining native GPU Top300 membership/order.
        matches = ((_iou(final['pred_boxes'], record['gt_boxes'])[query] >= .5)
                   & (label[:, None] == record['gt_labels'][None]) & capped[:, None])
        covered = matches.any(0)
        contributes = torch.zeros(300, dtype=torch.bool)
        contributes[query[matches.any(-1)]] = True
        matched = torch.zeros(1200, dtype=torch.bool)
        matched[source] = True
        legal_out = selected[~matched[selected] & ~contributes]
        is_selected = torch.zeros(1200, dtype=torch.bool)
        is_selected[selected] = True
        unselected = ~is_selected[source]
        small = other['gt_small'][destination]
        missing = unselected & ~covered[destination]
        eligible = missing & (len(legal_out) > 0)
        quality = _iou(pool['boxes'][source], record['gt_boxes'])[torch.arange(len(source)), destination]
        correct = pool['logits'][source].argmax(-1) == record['gt_labels'][destination]
        qualified = eligible & (quality >= .5) & correct
        expected = set(other['swaps']['positive_pool'].tolist())
        assert set(source[qualified].tolist()) == expected, (image_id, 'original qualified mismatch')
        for suffix, mask in (('all', torch.ones_like(small)), ('small', small)):
            totals[f'unselected_matched_{suffix}'] += int((unselected & mask).sum())
            totals[f'original_qualified_{suffix}'] += int((qualified & mask).sum())
            totals[f'broadened_{suffix}'] += int((eligible & mask).sum())
            totals[f'missing_but_no_legal_out_{suffix}'] += int((missing & ~eligible & mask).sum())
        totals['images_with_original'] += int(qualified.any())
        totals['images_with_broadened'] += int(eligible.any())
        totals['images_out_capacity_insufficient'] += int(eligible.sum() > len(legal_out))
        for lower, upper, name in bins:
            for is_correct in (False, True):
                mask = eligible & (quality >= lower) & (quality < upper) & (correct == is_correct)
                rows[name][str(is_correct)]['all'] += int(mask.sum())
                rows[name][str(is_correct)]['small'] += int((mask & small).sum())
        if eligible.any():
            per_image[image_id] = dict(qualified=int(qualified.sum()), broadened=int(eligible.sum()),
                                      qualified_small=int((qualified & small).sum()),
                                      broadened_small=int((eligible & small).sum()), legal_out=len(legal_out))
    assert totals['original_qualified_small'] == 587 and totals['original_qualified_all'] == 696
    for suffix in ('all', 'small'):
        totals[f'extra_{suffix}'] = totals[f'broadened_{suffix}'] - totals[f'original_qualified_{suffix}']
    totals['one_pass_all_pair_capacity'] = sum(min(row['broadened'], row['legal_out'])
                                              for row in per_image.values())
    result = dict(images=548, exact_cache_alignment=True, original_qualification_exact=True,
                  totals=totals, coarse_iou_by_C_class_correct=rows, per_image=per_image,
                  interpretation=('Counts of unique fixed pool-Hungarian GT correspondences, with legal '
                      'unmatched noncontributing selected candidates available. They are not evidence '
                      'that unselected candidates can be recovered, AP gains, or an oracle upper bound. '
                      'Only IoU>=.5 and C-argmax-correct qualifications are relaxed.'))
    output = Path(__file__).with_suffix('.json')
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({key: result[key] for key in ('totals', 'coarse_iou_by_C_class_correct')}, indent=2))
    print('output', output)


if __name__ == '__main__':
    main()
