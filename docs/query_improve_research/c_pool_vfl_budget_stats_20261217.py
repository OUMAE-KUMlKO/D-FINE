#!/usr/bin/env python3
"""CPU frozen-cache VFL decomposition; gradients are with respect to logits only."""
import json
import math
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

EXPERIMENT = Path('/cluster/home/zzy/D-FINE/output/c_native_class_ranking_20261217')
SOURCE = EXPERIMENT/'source'
sys.path.insert(0, str(SOURCE))
from src.zoo.dfine.dfine_criterion import DFINECriterion
from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy, box_iou

OUTPUT = Path(__file__).with_suffix('.json')
ALPHA, GAMMA = .75, 2.


def add(destination, values):
    for key, value in values.items():
        destination[key] = destination.get(key, 0) + value


def component_stats(loss, gradient, candidate_mask, term_mask):
    mask = candidate_mask[:, None] & term_mask
    values, selected_grad = loss.detach().double()[mask], gradient.double()[mask]
    masked_grad = gradient.double() * mask
    return dict(candidate_count=int(candidate_mask.sum()), class_logit_count=int(mask.sum()),
        loss_sum=float(values.sum()), gradient_l1=float(selected_grad.abs().sum()),
        gradient_square_sum=float(selected_grad.square().sum()),
        candidate_gradient_l2_sum=float(masked_grad.square().sum(-1).sqrt().sum()),
        gradient_positive_count=int((selected_grad > 0).sum()),
        gradient_negative_count=int((selected_grad < 0).sum()), gradient_zero_count=int((selected_grad == 0).sum()),
        gradient_positive_mass=float(selected_grad.clamp_min(0).sum()),
        gradient_negative_abs_mass=float((-selected_grad).clamp_min(0).sum()))


def positive_stats(probability, quality, correct, mask):
    p, q = probability[mask].double(), quality[mask].double()
    return dict(count=int(mask.sum()), gt_probability_sum=float(p.sum()), quality_sum=float(q.sum()),
                probability_below_quality=int((p < q).sum()), probability_above_quality=int((p > q).sum()),
                probability_equal_quality=int((p == q).sum()), c_argmax_correct=int(correct[mask].sum()))


def finish_component(raw, normalizer):
    result = dict(raw)
    terms, candidates = raw['class_logit_count'], raw['candidate_count']
    result['gradient_l2'] = math.sqrt(raw['gradient_square_sum'])
    result['loss_per_class_logit'] = raw['loss_sum']/terms if terms else None
    result['gradient_l1_per_class_logit'] = raw['gradient_l1']/terms if terms else None
    result['gradient_rms_per_class_logit'] = math.sqrt(raw['gradient_square_sum']/terms) if terms else None
    result['loss_per_candidate'] = raw['loss_sum']/candidates
    result['gradient_l1_per_candidate'] = raw['gradient_l1']/candidates
    result['mean_candidate_gradient_l2'] = raw['candidate_gradient_l2_sum']/candidates
    result['divided_by_num_boxes'] = {key: result[key]/normalizer
        for key in ('loss_sum', 'gradient_l1', 'gradient_l2', 'gradient_positive_mass', 'gradient_negative_abs_mass')}
    return result


def finish_positive(raw):
    count = raw['count']
    return dict(raw, gt_probability_mean=raw['gt_probability_sum']/count if count else None,
        quality_mean=raw['quality_sum']/count if count else None,
        probability_below_quality_fraction=raw['probability_below_quality']/count if count else None,
        probability_above_quality_fraction=raw['probability_above_quality']/count if count else None,
        c_argmax_correct_fraction=raw['c_argmax_correct']/count if count else None)


def main():
    torch.set_num_threads(1)
    cache = torch.load(EXPERIMENT/'results/records.pt', map_location='cpu', weights_only=False)['images']
    if len(cache) != 548:
        raise RuntimeError('Expected548 validation images')
    aggregate = {group: {term: {} for term in ('positive', 'negative', 'total')}
                 for group in ('selected300', 'unselected900')}
    positive_totals = {group: {} for group in ('selected300', 'unselected900', 'unselected_iou_below_0_5',
                                              'unselected_iou_ge_0_5')}
    per_image, gt_total, analytic_max_error, criterion_check = {}, 0, 0., None
    for image_id in sorted(cache):
        record = cache[image_id]
        pool = record['pool']
        logits = pool['logits'].detach().clone().requires_grad_()
        if logits.shape != (1200, 10):
            raise RuntimeError('Expected1200 candidates and10 classes')
        source, destination = record['matched_pool_local'], record['matched_gt']
        if source.unique().numel() != source.numel() or destination.unique().numel() != destination.numel():
            raise RuntimeError('Expected one-to-one original pool matching')
        labels = record['gt_labels'][destination]
        quality = box_iou(box_cxcywh_to_xyxy(pool['boxes'][source]),
                          box_cxcywh_to_xyxy(record['gt_boxes'][destination]))[0].diag().detach()
        positive = torch.zeros_like(logits, dtype=torch.bool)
        positive[source, labels] = True
        target_score = torch.zeros_like(logits)
        target_score[source, labels] = quality
        probability = logits.sigmoid().detach()
        weight = ALPHA * probability.pow(GAMMA) * (~positive) + target_score
        elements = F.binary_cross_entropy_with_logits(logits, target_score, weight=weight, reduction='none')
        gradient = torch.autograd.grad(elements.sum(), logits)[0]
        analytic = weight * (probability-target_score)
        error = float((gradient-analytic).abs().max())
        analytic_max_error = max(analytic_max_error, error)
        torch.testing.assert_close(gradient, analytic, atol=1e-7, rtol=1e-6)
        gt_count = len(record['gt_labels'])
        normalizer = max(gt_count, 1)
        gt_total += gt_count
        if criterion_check is None:
            criterion = DFINECriterion(matcher=None, weight_dict={'loss_vfl': 1.}, losses=['vfl'],
                                       alpha=ALPHA, gamma=GAMMA, num_classes=10)
            native_logits = logits.detach().clone().unsqueeze(0).requires_grad_()
            native = criterion.loss_labels_vfl(dict(pred_logits=native_logits, pred_boxes=pool['boxes'].unsqueeze(0)),
                [dict(labels=record['gt_labels'], boxes=record['gt_boxes'])], [(source, destination)], normalizer)['loss_vfl']
            native_gradient = torch.autograd.grad(native, native_logits)[0][0]
            manual_native_reduction = elements.detach().mean(0).sum()*1200/normalizer
            torch.testing.assert_close(native.detach(), manual_native_reduction, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(native_gradient, gradient/normalizer, atol=1e-7, rtol=1e-6)
            criterion_check = dict(image_id=image_id, num_boxes=normalizer, criterion_loss=float(native.detach()),
                manual_same_reduction_loss=float(manual_native_reduction),
                manual_element_sum_loss=float(elements.detach().double().sum()/normalizer),
                same_reduction_exact=torch.equal(native.detach(), manual_native_reduction),
                gradient_max_abs_difference=float((native_gradient-gradient/normalizer).abs().max()))
        selected = torch.zeros(1200, dtype=torch.bool)
        selected[record['modes']['original']['selected_local']] = True
        if int(selected.sum()) != 300:
            raise RuntimeError('Expected300 unique selected candidates')
        groups = dict(selected300=selected, unselected900=~selected)
        image_stats = dict(gt_count=gt_count, groups={})
        for group, candidate_mask in groups.items():
            image_stats['groups'][group] = {}
            for term, mask in (('positive', positive), ('negative', ~positive), ('total', torch.ones_like(positive))):
                raw = component_stats(elements, gradient, candidate_mask, mask)
                add(aggregate[group][term], raw)
                image_stats['groups'][group][term] = finish_component(raw, normalizer)
        p = probability[source, labels]
        correct = logits.detach()[source].argmax(-1) == labels
        positive_masks = dict(selected300=selected[source], unselected900=~selected[source],
            unselected_iou_below_0_5=(~selected[source]) & (quality < .5),
            unselected_iou_ge_0_5=(~selected[source]) & (quality >= .5))
        image_stats['matched_positive_scores'] = {}
        for group, mask in positive_masks.items():
            raw = positive_stats(p, quality, correct, mask)
            add(positive_totals[group], raw)
            image_stats['matched_positive_scores'][group] = finish_positive(raw)
        per_image[str(image_id)] = image_stats
    groups = {group: {term: finish_component(values, gt_total) for term, values in terms.items()}
              for group, terms in aggregate.items()}
    a, b = groups['selected300']['negative'], groups['unselected900']['negative']
    shares = {}
    for key in ('class_logit_count', 'loss_sum', 'gradient_l1', 'gradient_square_sum'):
        shares[key] = dict(extra900_share_of_all_negative=b[key]/(a[key]+b[key]),
                           extra900_over_selected300_negative=b[key]/a[key])
    shares['gradient_l2_ratio_extra900_over_selected300_negative'] = b['gradient_l2']/a['gradient_l2']
    for key in ('loss_sum', 'gradient_l1', 'gradient_square_sum'):
        shares[key]['extra900_negative_share_of_complete_pool'] = b[key]/sum(groups[group]['total'][key] for group in groups)
    report = dict(images=548, gt_total=gt_total, source=str(SOURCE), cache=str(EXPERIMENT/'results/records.pt'),
        criterion_check=criterion_check, every_image_autograd_analytic_checked=True, analytic_gradient_max_abs_error=analytic_max_error,
        formula=dict(alpha=ALPHA, gamma=GAMMA, original_loss_vfl_weight=1., focal_weight_detached=True,
            positive='q * BCEWithLogits(z,q), q=detached matched coarse-box IoU',
            negative='alpha * sigmoid(z).detach()**gamma * BCEWithLogits(z,0)',
            positive_gradient='q * (sigmoid(z)-q)', negative_gradient='alpha * sigmoid(z)**(gamma+1)',
            native_reduction='element_loss.mean(candidate_dim).sum()*1200/num_boxes, mathematically element_sum/num_boxes'),
        normalization='Raw sums are unnormalized. Aggregate divided_by_num_boxes uses global GTtotal over548 images; '
                      'per_image uses max(image GTcount,1). These display normalizations are not DDP minibatch/all-rank-mean normalization.',
        grouping='Positive means only the matched GT-class logit. All other class logits are negative, including '
                 'the other9 classes of matched candidates. Unselected900 includes its matched positives.',
        gradient_semantics='Gradients are dL/dlogit. Positive gradient mass pushes logits down under gradient descent; '
                           'negative gradient mass pushes up. L2 is sqrt(sum squared gradients), not additive across groups; '
                           'per-candidate meanL2 averages each candidate class-vector norm, including zero vectors.',
        groups=groups, negative_budget=shares,
        matched_positive_scores={group: finish_positive(raw) for group, raw in positive_totals.items()},
        limitations='Frozen matching and cached logits only; no claim about parameter-gradient dominance, '
                    'training dynamics, AP, or an appropriate negative weight. No background-negative small-GT grouping.',
        per_image=per_image)
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps(dict(gt_total=gt_total, criterion_check=criterion_check, negative_budget=shares,
        groups=groups, matched_positive_scores=report['matched_positive_scores']), indent=2))


if __name__ == '__main__':
    main()
