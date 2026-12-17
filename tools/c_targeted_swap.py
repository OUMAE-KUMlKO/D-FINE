"""Target-specific, no-gradient measurements of one actual candidate exchange."""
import torch

from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy, box_iou, generalized_box_iou
from tools.diagnose_c_coarse_geometry_transfer import coverage_masks


@torch.no_grad()
def target_measurement(output, target, gt_index, matcher):
    logits, boxes = output['pred_logits'][0].detach(), output['pred_boxes'][0].detach()
    labels, gt_boxes = target['labels'].to(logits.device), target['boxes'].to(boxes)
    gt_index = int(gt_index)
    expected = dict(alpha=.25, gamma=2., cost_class=2., cost_bbox=5., cost_giou=2.)
    if not matcher.use_focal_loss or any(getattr(matcher, key) != value for key,value in expected.items()):
        raise ValueError('Expected original focal matching costs2/5/2')
    sources, destinations = matcher(output, [dict(labels=labels, boxes=gt_boxes)])['indices'][0]
    matched = sources[destinations == gt_index]
    target_cost = dict(valid=False, matched_query=None, class_cost=None, bbox=None, giou=None, total=None)
    if matched.numel():
        query = int(matched.item())
        probability = logits[query, labels[gt_index]].sigmoid()
        positive = .25*(1-probability).square()*(-(probability+1e-8).log())
        negative = .75*probability.square()*(-(1-probability+1e-8).log())
        giou = generalized_box_iou(box_cxcywh_to_xyxy(boxes[query:query+1]),
                                   box_cxcywh_to_xyxy(gt_boxes[gt_index:gt_index+1]))[0, 0]
        terms = dict(class_cost=float(2*(positive-negative)),
                     bbox=float(5*(boxes[query]-gt_boxes[gt_index]).abs().sum()), giou=float(-2*giou))
        target_cost = dict(valid=True, matched_query=query, **terms, total=sum(terms.values()))
    top = logits.sigmoid().flatten().topk(min(300, logits.numel())).indices
    coverage = coverage_masks(boxes, logits, box_cxcywh_to_xyxy(gt_boxes), labels,
                              top_indices=top)['top300_per_class100']
    label = labels[gt_index]
    iou = box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(gt_boxes[gt_index:gt_index+1]))[0][:, 0]
    eligible = torch.where(iou >= .5)[0]
    global_cutoff = logits.flatten()[top[-1]]
    class_indices = logits[:, label].sigmoid().topk(min(100, len(logits))).indices
    class_cutoff = logits[class_indices[-1], label]
    query = int(eligible[logits[eligible, label].argmax()]) if eligible.numel() else None
    margin = dict(valid=query is not None, best_query=query, best_iou=float(iou.max()),
                  global_cutoff=float(global_cutoff), class_cutoff=float(class_cutoff),
                  value=float(logits[query, label]-torch.maximum(global_cutoff, class_cutoff))
                    if query is not None else None,
                  covered=bool(coverage['0.5'][gt_index]))
    return dict(target_cost=target_cost, margin=margin), coverage


@torch.no_grad()
def targeted_feedback(original_output, swap_output, target, gt_index, matcher):
    before, old = target_measurement(original_output, target, gt_index, matcher)
    after, new = target_measurement(swap_output, target, gt_index, matcher)
    coverage = {key:dict(gain=int((~old[key]&new[key]).sum()), loss=int((old[key]&~new[key]).sum()),
        old_count=int(old[key].sum()), new_count=int(new[key].sum()),
        target_before=bool(old[key][gt_index]), target_after=bool(new[key][gt_index]))
        for key in ('0.5', '0.75')}
    guard = any(row['loss'] for row in coverage.values())
    comparable = before['target_cost']['valid'] and after['target_cost']['valid']
    delta = after['target_cost']['total']-before['target_cost']['total'] if comparable else None
    label = -1 if guard else (1 if delta is not None and delta < -1e-6
                              else -1 if delta is not None and delta > 1e-6 else 0)
    margin_delta = after['margin']['value']-before['margin']['value'] \
        if before['margin']['valid'] and after['margin']['valid'] else None
    return dict(original=before, swap=after, target_cost_delta=delta,
                coverage=coverage, guard=bool(guard), label=label, budget_margin_delta=margin_delta)
