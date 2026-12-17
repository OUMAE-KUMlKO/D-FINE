#!/usr/bin/env python3
"""CPU diagnostic of cached swaps under a fixed-label focal set objective."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import sigmoid_focal_loss

EXPERIMENT = Path('/cluster/home/zzy/D-FINE/output/c_selection_gradient_probe_20261217')
SOURCE = EXPERIMENT/'source'
sys.path.insert(0, str(SOURCE))
from src.zoo.dfine.matcher import HungarianMatcher
from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
from tools.diagnose_c_selection_gradient_probe import direction_statistics

OUTPUT = Path(__file__).with_suffix('.json')


@torch.no_grad()
def set_objective(prediction, target, matcher, *, validate=False):
    logits, boxes = prediction['pred_logits'], prediction['pred_boxes']
    outputs = dict(pred_logits=logits[None], pred_boxes=boxes[None])
    if validate:
        with patch(HungarianMatcher.__module__+'.linear_sum_assignment', wraps=linear_sum_assignment) as assignment:
            source, destination = matcher(outputs, [target])['indices'][0]
        native_cost = assignment.call_args.args[0].detach().clone().double()
    else:
        source, destination = matcher(outputs, [target])['indices'][0]
    labels, targets = target['labels'], target['boxes']
    normalizer = max(len(labels), 1)
    one_hot = torch.zeros_like(logits)
    one_hot[source, labels[destination]] = 1
    focal = sigmoid_focal_loss(logits, one_hot, alpha=.25, gamma=2., reduction='none').double().sum()
    negative = sigmoid_focal_loss(logits, torch.zeros_like(logits), alpha=.25, gamma=2., reduction='none').double()
    positive = sigmoid_focal_loss(logits, torch.ones_like(logits), alpha=.25, gamma=2., reduction='none').double()
    giou = generalized_box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(targets)).double()
    l1_matrix = torch.cdist(boxes, targets, p=1).double()
    l1 = l1_matrix[source, destination].sum()
    giou_loss = (1-giou[source, destination]).sum()
    class_replacement = (positive-negative)[source, labels[destination]].sum()
    decomposed_focal = negative.sum()+class_replacement
    torch.testing.assert_close(focal, decomposed_focal, rtol=0, atol=1e-9)
    total = (2*focal+5*l1+2*giou_loss)/normalizer
    result = dict(total=float(total), class_focal_weighted=float(2*focal/normalizer),
        bbox_weighted=float(5*l1/normalizer), giou_weighted=float(2*giou_loss/normalizer),
        background_focal_constant_weighted=float(2*negative.sum()/normalizer),
        matched_class_replacement_weighted=float(2*class_replacement/normalizer),
        num_gt=len(labels), matched_count=len(source))
    validation = None
    if validate:
        standard_cost = 2*(positive-negative)[:, labels]+5*l1_matrix-2*giou
        chosen_cost = standard_cost[source, destination].sum()
        optimum_source, optimum_destination = linear_sum_assignment(standard_cost.numpy())
        optimum_cost = standard_cost[optimum_source, optimum_destination].sum()
        standard_decomposition = (2*negative.sum()+chosen_cost+2*len(source))/normalizer
        native_decomposition = (2*negative.sum()+native_cost[source, destination].sum()+2*len(source))/normalizer
        torch.testing.assert_close(total, standard_decomposition, rtol=0, atol=1e-9)
        # Only FP32 rounding and the native matcher's log epsilon may differ.
        if abs(float(chosen_cost-optimum_cost))/normalizer > 1e-6:
            raise RuntimeError('Native matcher is not consistent with the proposed focal set minimum')
        validation = dict(
            full_focal_matches_background_plus_pos_minus_neg=True,
            direct_total=float(total), standard_cost_decomposition=float(standard_decomposition),
            standard_decomposition_abs_error=float((total-standard_decomposition).abs()),
            actual_native_cost_decomposition=float(native_decomposition),
            native_epsilon_and_rounding_total_abs_difference=float((total-native_decomposition).abs()),
            native_vs_standard_cost_max_abs_difference=float((native_cost-standard_cost).abs().max()),
            normalized_native_assignment_gap_to_standard_minimum=float((chosen_cost-optimum_cost)/normalizer),
            standard_minimum_same_assignment=(source.tolist()==optimum_source.tolist()
                                              and destination.tolist()==optimum_destination.tolist()))
    return result, (source, destination), validation


def coverage_counts(record):
    return {area:{threshold:{key:record['coverage'][area]['top300_per_class100'][threshold][key]
                            for key in ('gain','loss')}
                  for threshold in ('0.5','0.75')} for area in ('all','small')}


def summarize(rows):
    gradient = [row['original_vfl_gradient'] for row in rows]
    dynamic = [row['dynamic_vfl_final_delta'] for row in rows]
    focal = [row['focal_set_delta'] for row in rows]
    agreed = sum((a>0)-(a<0)==(b>0)-(b<0) for a,b in zip(dynamic,focal))
    return dict(images=len(rows),
        dynamic_vs_focal_sign_agreement_count=agreed,
        dynamic_improves_focal_worsens=sum(a<0 and b>0 for a,b in zip(dynamic,focal)),
        dynamic_worsens_focal_improves=sum(a>0 and b<0 for a,b in zip(dynamic,focal)),
        gradient_vs_dynamic=direction_statistics(gradient, dynamic),
        gradient_vs_focal_set=direction_statistics(gradient, focal),
        old_gradient_recommends_swap=dict(count=sum(x<0 for x in gradient),
            focal_improvement=sum(x<0 and y<0 for x,y in zip(gradient,focal)),
            focal_worsening=sum(x<0 and y>0 for x,y in zip(gradient,focal))),
        dynamic_vfl_delta_mean=sum(dynamic)/len(rows) if rows else None,
        focal_set_delta_mean=sum(focal)/len(rows) if rows else None,
        coverage_loss_images=[row['image_id'] for row in rows if row['has_coverage_loss']],
        coverage_loss_images_called_improved_by_focal=[row['image_id'] for row in rows
            if row['has_coverage_loss'] and row['focal_set_delta']<0])


def local_actual_feedback(rows):
    """Observed endpoint preference with all-GT coverage protection; no fitting."""
    epsilon = 1e-6
    labels = []
    groups = {name:dict(count=0, image_ids=[],
        small_coverage={threshold:dict(gain=0, loss=0) for threshold in ('0.5','0.75')})
        for name in ('prefer_in','prefer_out','tie')}
    rejected = []
    for row in rows:
        if row['pair_iou'] <= 0:
            continue
        guard_loss = any(row['coverage']['all'][threshold]['loss']>0 for threshold in ('0.5','0.75'))
        delta = row['focal_set_delta']
        if guard_loss:
            label, reason = 'prefer_out', 'original_all_GT_coverage_loss'
            if delta < -epsilon:
                rejected.append(row['image_id'])
        elif delta < -epsilon:
            label, reason = 'prefer_in', 'cost_improvement_without_coverage_loss'
        elif delta > epsilon:
            label, reason = 'prefer_out', 'cost_worsening'
        else:
            label, reason = 'tie', 'cost_within_fixed_tolerance_and_no_coverage_loss'
        group = groups[label]
        group['count'] += 1
        group['image_ids'].append(row['image_id'])
        for threshold in ('0.5','0.75'):
            for key in ('gain','loss'):
                group['small_coverage'][threshold][key] += row['coverage']['small'][threshold][key]
        labels.append(dict(image_id=row['image_id'], label=label, reason=reason,
            focal_set_delta=delta, all_gt_coverage_guard_failed=guard_loss,
            all_coverage=row['coverage']['all'], small_coverage=row['coverage']['small']))
    return dict(local_pairs=len(labels), fixed_cost_tolerance=epsilon,
        guard='Any loss of originally covered GT under saved GPU Top300/perclass100 at IoU.5 or.75 forces prefer_out.',
        labels_use_GT_for_training_only=True,
        groups=groups, guard_rejected_cost_improvement_count=len(rejected),
        guard_rejected_cost_improvement_image_ids=rejected, per_image=labels,
        interpretation='Observed swap preference only; no requirement for newly covered GT, no training or AP claim.')


def main():
    torch.set_num_threads(1)
    records = torch.load(EXPERIMENT/'results/records.pt', map_location='cpu', weights_only=False)['images']
    assert len(records)==32 and all(row['pair_available'] for row in records.values())
    matcher = HungarianMatcher(dict(cost_class=2., cost_bbox=5., cost_giou=2.),
                               use_focal_loss=True, alpha=.25, gamma=2.)
    rows, first_check = [], None
    cached_matching_exact = 0
    for image_id in sorted(records):
        record = records[image_id]
        target = {key:record['target'][key] for key in ('boxes','labels')}
        results = {}
        for mode, cached_key in (('baseline','fixed_matching'), ('swap','dynamic_swap_matching')):
            result, indices, check = set_objective(record['final'][mode], target, matcher,
                                                   validate=first_check is None)
            if check is not None:
                first_check = dict(image_id=image_id, mode=mode, **check)
            cached = record[cached_key][0]
            exact = all(torch.equal(a,b) for a,b in zip(indices,cached))
            cached_matching_exact += int(exact)
            result['cpu_matching_exact_to_saved_gpu_matching'] = exact
            results[mode] = result
        coverage = coverage_counts(record)
        rows.append(dict(image_id=image_id, pair_iou=float(record['pairs']['pair_iou'][0]),
            original_vfl_gradient=record['gradients']['total']['dloss_dalpha'],
            dynamic_vfl_final_delta=record['endpoint_dynamic_delta']['total'],
            focal_set_delta=results['swap']['total']-results['baseline']['total'],
            focal_set=results, coverage=coverage,
            has_coverage_loss=any(entry['loss']>0 for group in coverage.values() for entry in group.values())))
    assert sum(row['pair_iou']>0 for row in rows)==23
    groups = dict(all32=rows, intersecting=[row for row in rows if row['pair_iou']>0],
                  zero_iou=[row for row in rows if row['pair_iou']==0])
    report = dict(cache=str(EXPERIMENT/'results/records.pt'), source=str(SOURCE), images=32,
        objective='[2*complete300x10 one-hot sigmoid focal(alpha.25,gamma2) +5*matchedL1 '
                  '+2*matched(1-GIoU)]/max(numGT,1); original Hungarian recomputed for each endpoint.',
        decomposition='2*all-background focal constant + matched[2*(positive-negative focal) '
                      '+5*L1-2*GIoU] +2*matched_count, then divide bynumGT.',
        first_native_matcher_validation=first_check,
        cpu_matchings_exact_to_cached_gpu_matching=cached_matching_exact,
        endpoint_matchings=64,
        numerical_note='Native matcher logs add1e-8, while torchvision focal uses stable BCE; '
                       'the first actual matcher cost matrix and standard-focal minimum are checked explicitly.',
        interpretation='A fixed-GT-label diagnostic utility, not a replacement training loss or evidence that original VFL is wrong. '
                       'Original gradient is the cached fixed-baseline VFL1/L1=5/GIoU=2 gradient, not a gradient of this new objective. '
                       'Compare per-image delta signs, not raw magnitudes between differently weighted objectives. '
                       'Coverage is the saved GPU globalTop300/perclass100 geometric-class diagnostic, not AP.',
        summary={name:summarize(values) for name,values in groups.items()},
        local_actual_feedback=local_actual_feedback(rows),
        coverage_loss_images=[row for row in rows if row['has_coverage_loss']],
        image604=next(row for row in rows if row['image_id']==604), per_image=rows)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(first_native_matcher_validation=first_check, matching_exact=cached_matching_exact,
        summary=report['summary'], image604=report['image604'],
        loss_image_deltas=[{key:row[key] for key in ('image_id','pair_iou','dynamic_vfl_final_delta','focal_set_delta','coverage')}
                           for row in rows if row['has_coverage_loss']]), indent=2))


if __name__ == '__main__':
    main()
