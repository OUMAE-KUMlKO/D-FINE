"""Independent full-pool supervision around the original D-FINE criterion."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from ...core import register


def _pairwise_iou(boxes, gt):
    widths = boxes[:, 2:].clamp_min(0)
    gt_widths = gt[:, 2:].clamp_min(0)
    lower = torch.maximum(boxes[:, None, :2] - widths[:, None] / 2,
                          gt[None, :, :2] - gt_widths[None] / 2)
    upper = torch.minimum(boxes[:, None, :2] + widths[:, None] / 2,
                          gt[None, :, :2] + gt_widths[None] / 2)
    intersection = (upper - lower).clamp_min(0).prod(-1)
    union = widths.prod(-1)[:, None] + gt_widths.prod(-1)[None] - intersection
    return intersection / union.clamp_min(torch.finfo(boxes.dtype).tiny)


@torch.no_grad()
def _make_labels(boxes, gt_boxes):
    """Detached hybrid association and the validated probe's GT-balanced labels.

    All indices are local to the incoming pool. Ambiguous candidates remain
    existence positives and can be Hungarian representatives; unmatched
    ambiguous candidates are ignored as representative negatives and in all
    relation supervision.
    """
    boxes = boxes.detach().float().as_subclass(torch.Tensor)
    gt = torch.as_tensor(gt_boxes, device=boxes.device, dtype=torch.float32)
    gt = gt.as_subclass(torch.Tensor).detach().reshape(-1, 4)
    count, gt_count = len(boxes), len(gt)
    owner = torch.full((count,), -1, dtype=torch.long, device=boxes.device)
    representative = boxes.new_zeros(count)
    best = torch.zeros(count, dtype=torch.long, device=boxes.device)
    positive = torch.zeros(count, dtype=torch.bool, device=boxes.device)

    if gt_count:
        iou = _pairwise_iou(boxes, gt)
        area_ratio = boxes[:, 2:].clamp_min(0).prod(-1)[:, None] / (
            gt[:, 2:].clamp_min(0).prod(-1)[None].clamp_min(torch.finfo(boxes.dtype).tiny)
        )
        inside = ((boxes[:, None, :2] - gt[None, :, :2]).abs()
                  <= gt[None, :, 2:] / 2).all(-1)
        eligible = (iou >= .3) | ((iou >= .05) & inside & (area_ratio >= .25) & (area_ratio <= 4))
        eligible_iou = iou.masked_fill(~eligible, -1)
        best = eligible_iou.argmax(-1)
        positive = eligible.any(-1)
        owner[positive] = best[positive]
        if gt_count > 1:
            top_two = eligible_iou.topk(2, dim=-1).values
            ambiguous = (eligible.sum(-1) > 1) & ((top_two[:, 0] - top_two[:, 1]) < .05)
            owner[ambiguous] = -2

        if positive.any():
            scale = gt[:, 2:].repeat(1, 2).clamp_min(1e-8)
            cost = 1 - iou + ((boxes[:, None] - gt[None]).abs() / scale[None]).mean(-1)
            # Losing one valid match must cost more than any possible saving
            # on the other edges. Dummy columns keep uncovered GT unmatched.
            dummy = (cost.masked_fill(~eligible, 0).max() + 1) * (gt_count + 1)
            assignment_cost = dummy.expand(gt_count, count + gt_count).clone()
            assignment_cost[:, :count] = cost.masked_fill(~eligible, torch.inf).T
            _, candidate_indices = linear_sum_assignment(assignment_cost.cpu().numpy())
            matched = candidate_indices[candidate_indices < count]
            representative[torch.as_tensor(matched, device=boxes.device)] = 1

    exists_weight = boxes.new_ones(count)
    counts = torch.bincount(best[positive], minlength=max(1, gt_count)).clamp_min(1).float()
    exists_weight[positive] = counts[best[positive]].reciprocal()

    rep_weight = boxes.new_ones(count)
    negative_group = torch.where(owner >= 0, owner, gt_count)
    negative = (representative == 0) & (owner != -2)
    counts = torch.bincount(negative_group[negative], minlength=gt_count + 1).clamp_min(1).float()
    rep_weight[negative] = counts[negative_group[negative]].reciprocal()
    rep_weight[(owner == -2) & (representative == 0)] = 0

    anchor_weight = boxes.new_zeros(count)
    owned = owner >= 0
    counts = torch.bincount(owner[owned], minlength=max(1, gt_count)).clamp_min(1).float()
    anchor_weight[owned] = counts[owner[owned]].reciprocal()
    return {"exists": positive.float(), "exists_weight": exists_weight,
            "representative": representative, "rep_weight": rep_weight,
            "owner": owner, "anchor_weight": anchor_weight}


def _balanced_bce(logits, targets, weights):
    """Average positive and negative weighted means, including absent halves."""
    losses = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none")
    positive = weights * (targets > 0)
    negative = weights * (targets == 0)
    return ((losses * positive).sum() / positive.sum().clamp_min(1e-8)
            + (losses * negative).sum() / negative.sum().clamp_min(1e-8)) / 2


@register()
class BoundaryQueryCriterion(nn.Module):
    """Keep original detection matching separate from all M query candidates.

    ``query_aux_outputs`` is one pool dictionary, whose boxes and score tensors
    already share local candidate order. ``ids`` and ``selected_local`` do not
    constrain auxiliary supervision or enter the base criterion's matches.
    Content/reference residuals are supervised by the original detection loss.
    """

    __inject__ = ["base_criterion"]

    def __init__(self, base_criterion, exists_weight=1.0, representative_weight=1.0,
                 relation_weight=0.25):
        super().__init__()
        self.base_criterion = base_criterion
        self.exists_weight = exists_weight
        self.representative_weight = representative_weight
        self.relation_weight = relation_weight

    def forward(self, outputs, targets, **kwargs):
        pool = outputs.get("query_aux_outputs")
        base_outputs = {key: value for key, value in outputs.items() if key != "query_aux_outputs"}
        losses = self.base_criterion(base_outputs, targets, **kwargs)
        if pool is None:
            return losses
        if len(targets) != len(pool["boxes"]):
            raise ValueError("Expected one target dictionary per query-pool batch item")

        exists_losses, representative_losses, relation_losses = [], [], []
        for batch_index, target in enumerate(targets):
            labels = _make_labels(pool["boxes"][batch_index], target["boxes"])
            exists_losses.append(_balanced_bce(pool["exists_logits"][batch_index],
                                               labels["exists"], labels["exists_weight"]))
            representative_losses.append(_balanced_bce(pool["representative_logits"][batch_index],
                                                       labels["representative"], labels["rep_weight"]))
            owner = labels["owner"]
            neighbor_owner = owner[pool["neighbor_indices"][batch_index]]
            valid = (pool["neighbor_valid"][batch_index]
                     & (owner[:, None] >= 0) & (neighbor_owner >= 0))
            relation_targets = (owner[:, None] == neighbor_owner).float()
            relation_weights = valid * labels["anchor_weight"][:, None]
            relation_losses.append(_balanced_bce(pool["relation_logits"][batch_index],
                                                 relation_targets, relation_weights))
        losses.update({"loss_query_exists": self.exists_weight * torch.stack(exists_losses).mean(),
                       "loss_query_rep": self.representative_weight * torch.stack(representative_losses).mean(),
                       "loss_query_relation": self.relation_weight * torch.stack(relation_losses).mean()})
        return losses
