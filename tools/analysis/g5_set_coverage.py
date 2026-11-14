"""Class-free GT-set utilities used only for supervision and diagnostics.

For F(S) = sum_g max_{i in S} u(i,g), each value is a candidate's exact
additional utility after excluding that candidate from the context set.
"""

import torch
import torch.nn.functional as F

from .g5_coverage_value import CoverageValueHead, _aligned_iou


class SetCoverageValueHead(CoverageValueHead):
    """The compatible 1,153-parameter head with unbounded positive output."""

    def forward(self, features):
        return F.softplus(self.net(features).squeeze(-1))


@torch.no_grad()
def coverage_utility(boxes, gt_boxes, definition="union", quality_weight=.01):
    """Build float32 candidate-GT utility, retaining all edges or nearest GT.

    The integer term counts IoU>=0.5 coverage; the small continuous term
    breaks coverage ties through localization quality. Inputs are cxcywh.
    """
    if boxes.ndim != 2 or boxes.shape[-1] != 4 or gt_boxes.ndim != 2 or gt_boxes.shape[-1] != 4:
        raise ValueError("Expected boxes[M,4] and gt_boxes[G,4] in cxcywh format")
    if definition not in ("union", "nearest"):
        raise ValueError("Coverage definition must be union or nearest")
    count = len(gt_boxes)
    if count == 0:
        return torch.zeros(len(boxes), 0, dtype=torch.float32, device=boxes.device)
    iou = _aligned_iou(boxes[:, None].float(), gt_boxes[None].to(boxes.device).float())
    utility = (iou >= .5).float() + (quality_weight / max(1, count)) * iou
    if definition == "nearest":
        nearest = iou.argmax(dim=1, keepdim=True)
        utility = torch.zeros_like(utility).scatter(1, nearest, utility.gather(1, nearest))
    return utility


@torch.no_grad()
def marginal_values(utility, selected_mask):
    """Exact leave-one-out marginal values for [B,M] or [B,P,M] contexts.

    For a selected candidate this is the loss from removing it; for an
    unselected candidate it is the gain from adding it. Two selected maxima
    per GT handle removal and tied representatives. Proposal contexts are
    processed separately so no [B,P,M,G] tensor is materialized.
    """
    if utility.ndim != 3 or selected_mask.ndim not in (2, 3):
        raise ValueError("Expected utility[B,M,G], mask[B,M] or mask[B,P,M]")
    if utility.shape[:2] != (selected_mask.shape[0], selected_mask.shape[-1]):
        raise ValueError("Utility and selection candidate dimensions must agree")
    single = selected_mask.ndim == 2
    masks = selected_mask[:, None] if single else selected_mask
    utility = utility.float()
    batch, count, gt_count = utility.shape
    result = utility.new_zeros(masks.shape)
    if count and gt_count:
        candidate = torch.arange(count, device=utility.device)[None, :, None]
        for proposal in range(masks.shape[1]):
            selected = masks[:, proposal, :, None]
            values, indices = utility.masked_fill(~selected, 0).topk(min(2, count), dim=1)
            best = values[:, 0]
            second = values[:, 1] if count > 1 else torch.zeros_like(best)
            is_best = selected & (candidate == indices[:, :1])
            remaining = torch.where(is_best, second[:, None], best[:, None])
            result[:, proposal] = (utility - remaining).clamp_min(0).sum(-1)
    return result[:, 0] if single else result


@torch.no_grad()
def coverage_change(utility, selected_indices, num_queries=300):
    """Per-image primary GT coverage changes against the original prefix.

    An edge covers a GT when utility>=1; fractional localization improvements
    do not count as newly covered instances. Zero-padded GT never contribute.
    """
    if utility.ndim != 3 or selected_indices.ndim != 2 or utility.shape[0] != selected_indices.shape[0]:
        raise ValueError("Expected utility[B,M,G] and selected_indices[B,Q]")
    if not 0 < num_queries <= utility.shape[1]:
        raise ValueError("Invalid original query count")
    original = (utility[:, :num_queries] >= 1).any(dim=1)
    indices = selected_indices[..., None].expand(-1, -1, utility.shape[-1])
    selected = (utility.gather(1, indices) >= 1).any(dim=1)
    gained = (selected & ~original).sum(dim=1)
    lost = (original & ~selected).sum(dim=1)
    return {"gained": gained, "lost": lost, "net": gained - lost,
            "original_covered": original.sum(dim=1), "selected_covered": selected.sum(dim=1)}
