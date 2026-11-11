"""Class-independent coverage supervision and trusted query-slot exchanges.

GT is used only by the three coverage label/statistic functions. Runtime
selection consumes frozen candidate features and precomputed local evidence.
"""

import math

import torch

from .g5_conditional_value import ConditionalValueHead
from .g5_relation_probe import reference_trust


class CoverageValueHead(ConditionalValueHead):
    """The same 34->32->1, 1,153-parameter MLP, now trained on coverage gains."""


def _aligned_iou(boxes, other):
    """IoU for broadcastable normalized cxcywh tensors, with aligned axes."""
    size, other_size = boxes[..., 2:].clamp_min(0), other[..., 2:].clamp_min(0)
    lower = torch.maximum(boxes[..., :2] - size / 2, other[..., :2] - other_size / 2)
    upper = torch.minimum(boxes[..., :2] + size / 2, other[..., :2] + other_size / 2)
    intersection = (upper - lower).clamp_min(0).prod(-1)
    union = size.prod(-1) + other_size.prod(-1) - intersection
    return intersection / union.clamp_min(torch.finfo(boxes.dtype).tiny)


@torch.no_grad()
def coverage_owner(boxes, gt_boxes, threshold=.5):
    """One maximum-IoU GT owner per candidate, or -1 below the threshold."""
    if boxes.ndim != 2 or boxes.shape[-1] != 4 or gt_boxes.ndim != 2 or gt_boxes.shape[-1] != 4:
        raise ValueError("Expected boxes[M,4] and gt_boxes[G,4] in cxcywh format")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Coverage threshold must be in [0,1]")
    if len(gt_boxes) == 0:
        return torch.full((len(boxes),), -1, dtype=torch.long, device=boxes.device)
    iou = _aligned_iou(boxes[:, None].float(), gt_boxes[None].to(boxes.device).float())
    value, owner = iou.max(dim=1)
    return owner.masked_fill(value < threshold, -1)


@torch.no_grad()
def coverage_values(owner, selected_mask):
    """0/1 additional distinct-GT coverage, leaving out each candidate itself."""
    if owner.ndim != 2 or selected_mask.ndim not in (2, 3):
        raise ValueError("Expected owner[B,M], mask[B,M] or mask[B,P,M]")
    if owner.shape[0] != selected_mask.shape[0] or owner.shape[-1] != selected_mask.shape[-1]:
        raise ValueError("Owner and selection candidate dimensions must agree")
    single = selected_mask.ndim == 2
    masks = selected_mask[:, None] if single else selected_mask
    result = torch.zeros_like(masks, dtype=torch.float32)
    _, proposals, count = masks.shape
    for row in range(len(owner)):
        _, group = torch.unique(owner[row], sorted=True, return_inverse=True)
        owned = owner[row] >= 0
        chosen = masks[row] & owned[None]
        counts = result.new_zeros(proposals, count)
        counts.scatter_add_(1, group[None].expand(proposals, -1), chosen.float())
        others = counts[:, group] - chosen.float()
        result[row] = ((others == 0) & owned[None]).float()
    return result[:, 0] if single else result


@torch.no_grad()
def coverage_change(owner, selected_indices, num_queries=300):
    """Per-image unique-GT changes against the native candidate-pool prefix."""
    if owner.ndim != 2 or selected_indices.ndim != 2 or owner.shape[0] != selected_indices.shape[0]:
        raise ValueError("Expected owner[B,M] and selected_indices[B,Q]")
    if not 0 < num_queries <= owner.shape[1]:
        raise ValueError("Invalid original query count")
    result = {key: [] for key in ("gained", "lost", "net", "original_covered", "selected_covered")}
    for row in range(len(owner)):
        original = owner[row, :num_queries]
        selected = owner[row, selected_indices[row]]
        original = original[original >= 0].unique()
        selected = selected[selected >= 0].unique()
        gained = (~torch.isin(selected, original)).sum()
        lost = (~torch.isin(original, selected)).sum()
        result["gained"].append(gained)
        result["lost"].append(lost)
        result["net"].append(gained - lost)
        result["original_covered"].append(owner.new_tensor(original.numel()))
        result["selected_covered"].append(owner.new_tensor(selected.numel()))
    return {key: torch.stack(values) for key, values in result.items()}


@torch.no_grad()
def prepare_coverage_pool(pool, relation_head, gate):
    """Precompute frozen relations and K-neighbor IoU without changing inputs.

    Only reference j must be trusted. The relation threshold masks evidence;
    accepted edges retain their original sigmoid probabilities without a ramp.
    """
    result = dict(pool)
    valid = pool["neighbor_valid"]
    indices = pool["neighbor_indices"].masked_fill(~valid, 0)
    batch, count, _ = indices.shape
    rows = torch.arange(batch, device=indices.device)[:, None, None]
    not_self = indices != torch.arange(count, device=indices.device)[None, :, None]
    valid = valid & not_self
    probability = relation_head(pool).sigmoid()
    if gate.get("enabled", False):
        threshold = float(gate["relation_threshold"])
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Relation threshold must be in [0,1]")
        trusted = reference_trust(pool, gate)
        trusted_j = trusted.gather(1, indices.reshape(batch, -1)).reshape_as(indices)
        effective = probability.masked_fill(~(valid & trusted_j & (probability >= threshold)), 0)
    else:
        effective = torch.zeros_like(probability)
    result["effective_relation"] = effective
    boxes = pool["boxes"]
    result["pair_iou"] = _aligned_iou(boxes[:, :, None], boxes[rows, indices]).masked_fill(~valid, 0)
    return result


def _selected_context(pool, selected_mask):
    state = pool["state"]
    if selected_mask.ndim not in (2, 3) or selected_mask.shape[0] != state.shape[0]:
        raise ValueError("Expected selected_mask[B,M] or selected_mask[B,P,M]")
    if selected_mask.shape[-1] != state.shape[1] or state.shape[-1] != 32:
        raise ValueError("Selection mask must match candidate states[B,M,32]")
    single = selected_mask.ndim == 2
    masks = selected_mask[:, None] if single else selected_mask
    batch, proposals, count = masks.shape
    valid = pool["neighbor_valid"]
    indices = pool["neighbor_indices"].masked_fill(~valid, 0)
    neighbor_selected = masks.gather(2, indices.reshape(batch, -1)[:, None].expand(-1, proposals, -1))
    neighbor_selected = neighbor_selected.reshape(batch, proposals, count, -1)
    not_self = indices != torch.arange(count, device=indices.device)[None, :, None]
    effective_mask = neighbor_selected & valid[:, None] & not_self[:, None]
    relations = pool["effective_relation"][:, None].masked_fill(~effective_mask, 0)
    geometry = pool["pair_iou"][:, None].masked_fill(~effective_mask, 0)
    return masks, relations.amax(-1), geometry.amax(-1), single


def coverage_features(pool, selected_mask):
    """state32 + strongest trusted relation + maximum selected-neighbor IoU."""
    masks, relation, geometry, single = _selected_context(pool, selected_mask)
    state = pool["state"][:, None].expand(-1, masks.shape[1], -1, -1)
    result = torch.cat((state, torch.stack((relation, geometry), -1)), -1)
    return result[:, 0] if single else result


@torch.no_grad()
def redundant_candidates(pool, selected_mask):
    """Selected candidates with a different selected, trusted same-instance reference."""
    masks, relation, _, single = _selected_context(pool, selected_mask)
    result = masks & (relation > 0)
    return result[:, 0] if single else result


@torch.no_grad()
def select_coverage_swaps(pool, head, policy, num_queries=300):
    """Bounded positive-gain exchanges, removing only trusted redundant slots."""
    batch, count = pool["state"].shape[:2]
    if not 0 < num_queries <= count:
        raise ValueError("Invalid query count")
    device = pool["state"].device
    selected = torch.arange(num_queries, device=device)[None].expand(batch, -1).clone()
    if not policy.get("enabled", False) or count == num_queries:
        return selected
    rounds = int(policy.get("max_swaps", 8))
    removals = min(int(policy.get("remove_candidates", 8)), num_queries)
    additions = min(int(policy.get("incoming_candidates", 32)), count - num_queries)
    margin = float(policy.get("margin", 0.))
    if rounds < 0 or min(removals, additions) < 1 or not math.isfinite(margin) or margin < 0:
        raise ValueError("Invalid swap budget, proposal counts, or margin")
    chosen = torch.zeros(batch, count, dtype=torch.bool, device=device)
    chosen.scatter_(1, selected, True)
    banned = torch.zeros_like(chosen)
    active = torch.ones(batch, dtype=torch.bool, device=device)
    rows = torch.arange(batch, device=device)
    for _ in range(rounds):
        values = head(coverage_features(pool, chosen))
        redundant = redundant_candidates(pool, chosen)
        old = values.masked_fill(~redundant, torch.inf).argsort(dim=1, stable=True)[:, :removals]
        incoming = values.masked_fill(chosen | banned, -torch.inf).argsort(
            dim=1, descending=True, stable=True)[:, :additions]
        valid_old = redundant.gather(1, old)
        valid_incoming = ~(chosen | banned).gather(1, incoming)
        remainder = chosen[:, None].expand(-1, removals, -1).clone()
        remainder.scatter_(2, old[..., None], False)
        features = coverage_features(pool, remainder)
        old_features = features.gather(2, old[..., None, None].expand(-1, -1, 1, 34))
        new_features = features.gather(2, incoming[:, None, :, None].expand(-1, removals, -1, 34))
        proposal_values = head(torch.cat((old_features, new_features), dim=2))
        gains = (proposal_values[..., 1:] - proposal_values[..., :1]).masked_fill(
            ~(valid_old[..., None] & valid_incoming[:, None]), -torch.inf)
        best_gain, best_pair = gains.flatten(1).max(1)
        removed = old.gather(1, (best_pair // additions)[:, None]).squeeze(1)
        added = incoming.gather(1, (best_pair % additions)[:, None]).squeeze(1)
        accept = active & (best_gain > margin)
        chosen[rows, removed] &= ~accept
        chosen[rows, added] |= accept
        banned[rows, removed] |= accept
        selected = torch.where((selected == removed[:, None]) & accept[:, None], added[:, None], selected)
        active = accept
    return selected
