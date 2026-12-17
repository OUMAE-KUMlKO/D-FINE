"""Training labels from actual candidate swaps with all-GT coverage protection."""
import torch
from torch.nn import functional as F
from torchvision.ops import sigmoid_focal_loss

from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
from tools.c_independent_selection_gradient import plan_independent_local_probe
from tools.diagnose_c_coarse_geometry_transfer import coverage_masks


THRESHOLDS = ('0.5', '0.75')
COST_EPSILON = 1e-6


@torch.no_grad()
def focal_set_objective(outputs, targets, matcher):
    """Per-image complete focal set cost; components include weights2/5/2.

    Matching is native and recomputed independently for each image. Every
    candidate/class is a background term except its matched one-hot GT class.
    Accumulation matches the FP64-sum CPU diagnostic, without model gradients.
    """
    expected = dict(alpha=.25, gamma=2., cost_class=2., cost_bbox=5., cost_giou=2.)
    if not matcher.use_focal_loss or any(getattr(matcher, key) != value for key,value in expected.items()):
        raise ValueError('Expected original focal matcher alpha.25/gamma2 and costs2/5/2')
    rows = []
    for batch, target in enumerate(targets):
        logits = outputs['pred_logits'][batch].detach()
        boxes = outputs['pred_boxes'][batch].detach()
        actual_target = dict(boxes=target['boxes'].detach().to(boxes),
                             labels=target['labels'].detach().to(logits.device))
        source, destination = matcher(dict(pred_logits=logits[None], pred_boxes=boxes[None]),
                                      [actual_target])['indices'][0]
        source, destination = source.to(logits.device), destination.to(logits.device)
        one_hot = torch.zeros_like(logits)
        one_hot[source, actual_target['labels'][destination]] = 1
        normalizer = max(len(actual_target['labels']), 1)
        focal = sigmoid_focal_loss(logits, one_hot, alpha=.25, gamma=2., reduction='none').double().sum()
        distance = torch.cdist(boxes, actual_target['boxes'], p=1).double()
        giou = generalized_box_iou(box_cxcywh_to_xyxy(boxes),
                                   box_cxcywh_to_xyxy(actual_target['boxes'])).double()
        components = dict(class_focal=2*focal/normalizer,
            bbox=5*distance[source, destination].sum()/normalizer,
            giou=2*(1-giou[source, destination]).sum()/normalizer)
        rows.append(dict(components, total=sum(components.values()),
            num_gt=torch.tensor(len(actual_target['labels']), dtype=torch.long, device=logits.device),
            matched_count=torch.tensor(len(source), dtype=torch.long, device=logits.device)))
    return {key:torch.stack([row[key] for row in rows]) for key in rows[0]}


@torch.no_grad()
def build_actual_swap_feedback(original_output, swap_output, targets, pairs, matcher):
    """Prefer lower set cost only when no original covered GT is lost.

    Coverage uses native-device global class/query Top300 then per-class100.
    A pair need not add a newly covered target; GT is solely a training label.
    """
    original_cost = focal_set_objective(original_output, targets, matcher)
    swap_cost = focal_set_objective(swap_output, targets, matcher)
    delta = swap_cost['total']-original_cost['total']
    count_rows = {name:[] for name in ('old_covered', 'new_covered', 'gain', 'loss')}
    original_top, swapped_top = [], []
    for batch, target in enumerate(targets):
        gt_boxes = box_cxcywh_to_xyxy(target['boxes'].detach()).to(original_output['pred_boxes'])
        labels = target['labels'].detach().to(original_output['pred_logits'].device)
        coverages = []
        for output, top_list in ((original_output, original_top), (swap_output, swapped_top)):
            logits = output['pred_logits'][batch].detach()
            top = logits.sigmoid().flatten().topk(min(300, logits.numel())).indices
            top_list.append(top)
            coverages.append(coverage_masks(output['pred_boxes'][batch].detach(), logits,
                gt_boxes, labels, top_indices=top)['top300_per_class100'])
        before, after = coverages
        count_rows['old_covered'].append(torch.stack([before[key].sum() for key in THRESHOLDS]))
        count_rows['new_covered'].append(torch.stack([after[key].sum() for key in THRESHOLDS]))
        count_rows['gain'].append(torch.stack([(~before[key]&after[key]).sum() for key in THRESHOLDS]))
        count_rows['loss'].append(torch.stack([(before[key]&~after[key]).sum() for key in THRESHOLDS]))
    coverage = {key:torch.stack(values) for key,values in count_rows.items()}
    batch_indices = pairs['batch_indices'].detach().to(delta.device)
    if batch_indices.unique().numel() != batch_indices.numel():
        raise ValueError('Actual feedback expects at most one proposed swap per image')
    has_pair = torch.zeros(len(targets), dtype=torch.bool, device=delta.device)
    has_pair[batch_indices] = True
    guard = coverage['loss'].gt(0).any(-1)&has_pair
    image_labels = torch.zeros(len(targets), dtype=torch.long, device=delta.device)
    image_labels[(delta < -COST_EPSILON)&~guard&has_pair] = 1
    image_labels[((delta > COST_EPSILON)|guard)&has_pair] = -1
    return dict(labels=image_labels[batch_indices], image_labels=image_labels,
        pairs={key:value.detach() for key,value in pairs.items()},
        cost_original=original_cost, cost_swap=swap_cost, delta=delta,
        coverage=coverage, coverage_thresholds=THRESHOLDS,
        guard_override=guard, guard_rejected_cost_improvement=guard&(delta < -COST_EPSILON),
        top300_original=torch.stack(original_top), top300_swap=torch.stack(swapped_top))


def actual_swap_ranking_loss(live_scores, pairs, labels, normalizer):
    """Pair softplus sum / caller's all-rank mean effective-label count."""
    labels = labels.detach().to(live_scores)
    valid = labels != 0
    if not bool(valid.any()):
        return live_scores.sum()*0
    batch = pairs['batch_indices'].detach().to(live_scores.device)[valid]
    incoming = pairs['in_pool_indices'].detach().to(live_scores.device)[valid]
    outgoing = pairs['out_pool_indices'].detach().to(live_scores.device)[valid]
    gap = live_scores[batch, incoming]-live_scores[batch, outgoing]
    denominator = torch.as_tensor(normalizer, dtype=live_scores.dtype,
                                  device=live_scores.device).detach().clamp_min(1)
    return F.softplus(-labels[valid]*gap).sum()/denominator
