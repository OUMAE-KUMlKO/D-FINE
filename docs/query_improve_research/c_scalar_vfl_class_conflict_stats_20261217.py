#!/usr/bin/env python3
"""CPU-only zero-residual scalar-gradient comparison on fixed C pool matches."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from c_pool_vfl_budget_stats_20261217 import (
    ALPHA, GAMMA, EXPERIMENT, SOURCE, DFINECriterion,
    box_cxcywh_to_xyxy, box_iou,
)


OUTPUT = Path(__file__).with_suffix('.json')
GT_CACHE = Path('/cluster/home/zzy/D-FINE/output/c_qualified_swap_oracle_retry_20261217/results/records.pt')
GRAD_EPS = 1e-6  # Raw per-candidate derivative; excludes numerical near-zero signs.


def gradient_stats(values, normalizer):
    count = values.numel()
    return dict(
        mean=float(values.mean()) if count else None,
        l1=float(values.abs().sum()),
        mean_abs=float(values.abs().mean()) if count else None,
        l1_divided_by_global_gt=float(values.abs().sum()) / normalizer,
        push_up_count=int((values < -GRAD_EPS).sum()),
        push_down_count=int((values > GRAD_EPS).sum()),
        near_zero_count=int((values.abs() <= GRAD_EPS).sum()),
        push_up_abs_mass=float((-values).clamp_min(0).sum()),
        push_down_mass=float(values.clamp_min(0).sum()),
    )


def describe(data, mask, normalizer):
    chosen = {key: value[mask] for key, value in data.items()}
    count = int(mask.sum())
    gt, proxy, scalar = (chosen[key] for key in ('gt_gradient', 'proxy_gradient', 'scalar_gradient'))
    conflict_masks = dict(
        gt_up_proxy_down=(gt < -GRAD_EPS) & (proxy > GRAD_EPS),
        gt_up_proxy_near_zero=(gt < -GRAD_EPS) & (proxy.abs() <= GRAD_EPS),
        scalar_up_proxy_down=(scalar < -GRAD_EPS) & (proxy > GRAD_EPS),
        scalar_up_proxy_near_zero=(scalar < -GRAD_EPS) & (proxy.abs() <= GRAD_EPS),
        scalar_down_proxy_up=(scalar > GRAD_EPS) & (proxy < -GRAD_EPS),
        scalar_down_proxy_near_zero=(scalar > GRAD_EPS) & (proxy.abs() <= GRAD_EPS),
    )
    result = dict(
        count=count,
        quality_zero_count=int((chosen['quality'] == 0).sum()),
        quality_above_pmax_count=int((chosen['quality'] > chosen['pmax']).sum()),
        c_argmax_correct=int(chosen['correct'].sum()),
        means={key: float(chosen[key].mean()) if count else None for key in
               ('quality', 'pgt', 'pmax', 'logit_class_margin', 'probability_class_margin', 'other_class_negative_gradient')},
        gradients={key: gradient_stats(chosen[key], normalizer)
                   for key in ('gt_gradient', 'proxy_gradient', 'scalar_gradient')},
        conflicts={},
    )
    for key, conflict in conflict_masks.items():
        n = int(conflict.sum())
        result['conflicts'][key] = dict(
            count=n, fraction_of_group=n/count if count else None,
            means={field: float(chosen[field][conflict].mean()) if n else None for field in
                   ('quality', 'pgt', 'pmax', 'logit_class_margin', 'probability_class_margin')},
            gradients={field: gradient_stats(chosen[field][conflict], normalizer) for field in
                       ('gt_gradient', 'proxy_gradient', 'scalar_gradient')},
        )
    return result


def check_first_image(record, q, positive, labels, expected_proxy, expected_scalar):
    """Differentiate FP32 losses through an independent zero scalar per candidate."""
    logits = record['pool']['logits'].detach()
    source, destination = record['matched_pool_local'], record['matched_gt']
    num_boxes = max(len(record['gt_labels']), 1)
    delta = torch.zeros(1200, dtype=torch.float32, requires_grad=True)
    criterion = DFINECriterion(matcher=None, weight_dict={'loss_vfl': 1.}, losses=['vfl'],
                              alpha=ALPHA, gamma=GAMMA, num_classes=10)
    loss = criterion.loss_labels_vfl(
        dict(pred_logits=(logits + delta[:, None]).unsqueeze(0),
             pred_boxes=record['pool']['boxes'].unsqueeze(0)),
        [dict(labels=record['gt_labels'], boxes=record['gt_boxes'])],
        [(source, destination)], num_boxes)['loss_vfl']
    proxy_gradient = torch.autograd.grad(loss, delta)[0].double() * num_boxes

    scalar_delta = torch.zeros(1200, dtype=torch.float32, requires_grad=True)
    scalar_logits = logits.amax(-1) + scalar_delta
    p = scalar_logits.sigmoid().detach()
    scalar_weight = q + ALPHA * p.pow(GAMMA) * (~positive)
    scalar_elements = F.binary_cross_entropy_with_logits(
        scalar_logits, q, weight=scalar_weight, reduction='none')
    scalar_gradient = torch.autograd.grad(scalar_elements.sum()/num_boxes, scalar_delta)[0].double() * num_boxes
    torch.testing.assert_close(proxy_gradient, expected_proxy, atol=2e-7, rtol=2e-5)
    torch.testing.assert_close(scalar_gradient, expected_scalar, atol=2e-7, rtol=2e-5)
    return dict(num_boxes=num_boxes, proxy_source_criterion_loss=float(loss.detach()),
                proxy_gradient_max_abs_difference=float((proxy_gradient-expected_proxy).abs().max()),
                scalar_gradient_max_abs_difference=float((scalar_gradient-expected_scalar).abs().max()),
                float32_autograd_vs_float64_formula_atol=2e-7, rtol=2e-5)


def main():
    torch.set_num_threads(1)
    cache = torch.load(EXPERIMENT/'results/records.pt', map_location='cpu', weights_only=False)['images']
    gt_cache = torch.load(GT_CACHE, map_location='cpu', weights_only=False)['images']
    assert set(cache) == set(gt_cache) and len(cache) == 548
    rows, first_check, gt_total = [], None, 0
    totals = dict(proxy_loss=0., scalar_loss=0., proxy_gradient_l1=0., scalar_gradient_l1=0.,
                  unmatched_count=0, unmatched_proxy_gradient_l1=0., unmatched_scalar_gradient_l1=0.)
    for image_id in sorted(cache):
        record, gt_record = cache[image_id], gt_cache[image_id]
        pool = record['pool']
        for left, right in ((pool['ids'], gt_record['pool_ids']), (pool['boxes'], gt_record['pool_boxes']),
                            (record['gt_boxes'], gt_record['gt_boxes']), (record['gt_labels'], gt_record['gt_labels']),
                            (record['modes']['original']['selected_local'], gt_record['selected_original'])):
            assert torch.equal(left, right), (image_id, 'cache identity mismatch')
        logits = pool['logits'].double()
        assert logits.shape == (1200, 10)
        source, destination = record['matched_pool_local'], record['matched_gt']
        assert source.unique().numel() == source.numel() and destination.unique().numel() == destination.numel()
        labels = record['gt_labels'][destination]
        quality = box_iou(box_cxcywh_to_xyxy(pool['boxes'][source]),
                          box_cxcywh_to_xyxy(record['gt_boxes'][destination]))[0].diag().detach()
        assert bool(torch.isfinite(quality).all()) and bool(((quality >= 0) & (quality <= 1)).all())
        q = torch.zeros(1200, dtype=torch.float32)
        q[source] = quality
        positive = torch.zeros(1200, dtype=torch.bool)
        positive[source] = True
        class_positive = torch.zeros_like(logits, dtype=torch.bool)
        class_positive[source, labels] = True
        target = torch.zeros_like(logits)
        target[source, labels] = quality.double()
        p = logits.sigmoid()
        negative_gradient = ALPHA*p.pow(GAMMA+1)*(~class_positive)
        class_gradient = negative_gradient + target*(p-target)
        proxy_gradient = class_gradient.sum(-1)
        pmax = logits.amax(-1).sigmoid()
        scalar_gradient = torch.where(positive, q.double()*(pmax-q.double()), ALPHA*pmax.pow(GAMMA+1))
        proxy_weight = target + ALPHA*p.pow(GAMMA)*(~class_positive)
        scalar_weight = q.double() + ALPHA*pmax.pow(GAMMA)*(~positive)
        totals['proxy_loss'] += float(F.binary_cross_entropy_with_logits(logits, target, weight=proxy_weight, reduction='sum'))
        totals['scalar_loss'] += float(F.binary_cross_entropy_with_logits(logits.amax(-1), q.double(), weight=scalar_weight, reduction='sum'))
        totals['proxy_gradient_l1'] += float(proxy_gradient.abs().sum())
        totals['scalar_gradient_l1'] += float(scalar_gradient.abs().sum())
        totals['unmatched_count'] += int((~positive).sum())
        totals['unmatched_proxy_gradient_l1'] += float(proxy_gradient[~positive].sum())
        totals['unmatched_scalar_gradient_l1'] += float(scalar_gradient[~positive].sum())
        if first_check is None:
            first_check = dict(image_id=image_id, **check_first_image(record, q, positive, labels, proxy_gradient, scalar_gradient))
        selected = torch.zeros(1200, dtype=torch.bool)
        selected[record['modes']['original']['selected_local']] = True
        assert int(selected.sum()) == 300
        top2 = logits.topk(2, dim=-1).values
        rows.append(dict(quality=quality.double(), pgt=p[source, labels], pmax=pmax[source],
            logit_class_margin=(top2[:, 0]-top2[:, 1])[source],
            probability_class_margin=(top2[:, 0].sigmoid()-top2[:, 1].sigmoid())[source],
            gt_gradient=class_gradient[source, labels], proxy_gradient=proxy_gradient[source],
            scalar_gradient=scalar_gradient[source], other_class_negative_gradient=negative_gradient[source].sum(-1),
            selected=selected[source], correct=logits[source].argmax(-1)==labels,
            small=gt_record['gt_small'][destination]))
        gt_total += len(record['gt_labels'])
    data = {key: torch.cat([row[key] for row in rows]) for key in rows[0]}
    assert gt_total == 38759 and len(data['quality']) == gt_total
    assert int(data['small'].sum()) == 26575
    base_masks = dict(all=torch.ones(gt_total, dtype=torch.bool), selected=data['selected'],
                      unselected=~data['selected'], small=data['small'],
                      selected_small=data['selected']&data['small'], unselected_small=(~data['selected'])&data['small'])
    groups = {}
    for name, mask in base_masks.items():
        groups[name] = describe(data, mask, gt_total)
        groups[name]['by_class_and_quality'] = {
            f'{classification}/{quality_group}': describe(data, mask & class_mask & quality_mask, gt_total)
            for classification, class_mask in (('correct', data['correct']), ('incorrect', ~data['correct']))
            for quality_group, quality_mask in (('iou_ge_0_5', data['quality']>=.5), ('iou_below_0_5', data['quality']<.5))}
    report = dict(images=548, gt_total=gt_total, source=str(SOURCE), cache=str(EXPERIMENT/'results/records.pt'),
        small_gt_cache=str(GT_CACHE), cache_alignment_exact=True, first_image_check=first_check,
        formula=dict(alpha=ALPHA, gamma=GAMMA, focal_weight_detached=True,
            matched_gt_class_gradient='q*(pGT-q)',
            proxy_allclass_scalar_gradient='q*(pGT-q)+alpha*sum(other-class probabilities**(gamma+1))',
            matched_class_agnostic_scalar_gradient='q*(pmax-q)',
            unmatched_proxy_gradient='alpha*sum(all-class probabilities**(gamma+1))',
            unmatched_class_agnostic_gradient='alpha*pmax**(gamma+1)',
            zero_quality='Matched q=0 gives zero positive/objectness weight; the other9 class negatives still affect proxy.'),
        sign_semantics='dL/dscalar: negative pushes ranking score up; positive pushes down under gradient descent.',
        precision='Source coarse IoU targets calculated in FP32 exactly as original criterion, then promoted; formulas use FP64. '
                  'FP32 source criterion and standalone scalar loss checked by autograd on first image.',
        near_zero_raw_gradient_tolerance=GRAD_EPS,
        normalization='Reported means/L1/masses use raw per-candidate derivatives before num_boxes division. '
                      'l1_divided_by_global_gt divides by38759 for reporting, not DDP minibatch normalization. '
                      'Both proposed losses use the same num_boxes normalization.',
        class_margin='logit_class_margin=max logit-second max logit; probability_class_margin is also included descriptively.',
        evaluated_at='Zero independent-head residual on original checkpoint; no 24969 trained head loaded.',
        totals=totals, totals_divided_by_global_gt={key:value/gt_total for key,value in totals.items() if key!='unmatched_count'},
        matched_groups=groups,
        limitations='Fixed pool matching/logits and logit-level scalar derivatives only. This does not establish parameter-gradient '
                    'conflict, training dynamics or AP benefits; class-agnostic quality can reward wrong-class candidates. '
                    'No new selector fit, training, GPU forward, or model changes.')
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    compact = {name: dict(count=group['count'],
        gt_up_proxy_down=group['conflicts']['gt_up_proxy_down']['count'],
        gt_up_proxy_near_zero=group['conflicts']['gt_up_proxy_near_zero']['count'],
        scalar_up_proxy_down=group['conflicts']['scalar_up_proxy_down']['count'],
        scalar_down_proxy_up=group['conflicts']['scalar_down_proxy_up']['count'],
        conflict_proxy_gradient_l1=group['conflicts']['gt_up_proxy_down']['gradients']['proxy_gradient']['l1'])
        for name,group in groups.items()}
    print(json.dumps(dict(first_image_check=first_check, totals=totals, matched_groups=compact), indent=2))


if __name__ == '__main__':
    main()
