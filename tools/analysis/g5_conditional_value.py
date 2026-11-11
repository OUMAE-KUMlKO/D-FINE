"""Small conditional value head and trusted, bounded query replacements.

Only ``marginal_targets`` consumes GT associations. The selection functions use
frozen candidate predictions and never alter query content or reference boxes.
"""

import math

import torch
from torch import nn

from .g5_relation_soft_selection import select_relation_soft


class ConditionalValueHead(nn.Module):
    """Same 1,153-parameter architecture as the original representative head."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(34, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, features):
        return self.net(features).squeeze(-1).sigmoid()


@torch.no_grad()
def trusted_relations(pool, gate):
    """Gate directed relations, without excluding either endpoint from queries."""
    logits = pool["relation_logits"]
    if not gate.get("enabled", True):
        return torch.zeros_like(logits)
    threshold = float(gate["relation_threshold"])
    if not 0 <= threshold < 1:
        raise ValueError("relation_threshold must be in [0,1)")
    valid = pool["neighbor_valid"]
    indices = pool["neighbor_indices"].masked_fill(~valid, 0)
    batch, count, _ = indices.shape
    own_trusted = ((pool["exists_logits"].sigmoid() >= gate["exists_threshold"])
                   & (pool["logits"].sigmoid().amax(-1) >= gate["class_threshold"]))
    neighbor_trusted = own_trusted.gather(1, indices.reshape(batch, -1)).reshape_as(indices)
    valid = (valid & own_trusted[..., None] & neighbor_trusted
             & (indices != torch.arange(count, device=indices.device)[None, :, None]))
    probability = ((logits.sigmoid() - threshold) / (1 - threshold)).clamp(0, 1)
    return probability.masked_fill(~valid, 0)


def conditional_features(pool, selected_mask):
    """Build state32 plus two summaries for [B,M] or [B,proposals,M] masks."""
    state = pool["state"]
    if selected_mask.ndim not in (2, 3) or selected_mask.shape[0] != state.shape[0]:
        raise ValueError("Expected selected_mask [B,M] or [B,P,M]")
    if selected_mask.shape[-1] != state.shape[1] or state.shape[-1] != 32:
        raise ValueError("Selection mask must match 32-dimensional candidate states")
    single = selected_mask.ndim == 2
    masks = selected_mask[:, None] if single else selected_mask
    batch, proposals, count = masks.shape
    valid = pool["neighbor_valid"]
    indices = pool["neighbor_indices"].masked_fill(~valid, 0)
    flat_indices = indices.reshape(batch, -1)[:, None].expand(-1, proposals, -1)
    selected_neighbors = masks.gather(2, flat_indices).reshape(batch, proposals, count, -1)
    not_self = indices != torch.arange(count, device=indices.device)[None, :, None]
    relations = pool["effective_relation"][:, None].masked_fill(
        ~(selected_neighbors & valid[:, None] & not_self[:, None]), 0)
    class_probability = pool["logits"].sigmoid().amax(-1)
    neighbor_quality = class_probability.gather(1, indices.reshape(batch, -1)).reshape_as(indices)
    context = torch.stack((relations.amax(-1),
                           (relations * neighbor_quality[:, None]).amax(-1)), dim=-1)
    result = torch.cat((state[:, None].expand(-1, proposals, -1, -1), context), dim=-1)
    return result[:, 0] if single else result


@torch.no_grad()
def marginal_targets(owner, quality, selected_mask):
    """GT-only gain against the selected set, excluding each candidate itself.

    Owners are single GT assignments; negative owners get zero targets. The
    caller excludes ambiguous owner=-2 from the training loss. Two maxima per
    owner preserve correct leave-one-out targets, including tied best boxes.
    """
    if owner.shape != quality.shape or owner.shape != selected_mask.shape or owner.ndim != 2:
        raise ValueError("owner, quality, and selected_mask must have shape [B,M]")
    target = torch.zeros_like(quality)
    count = owner.shape[1]
    row_indices = torch.arange(count, device=owner.device)
    for row in range(owner.shape[0]):
        _, group = torch.unique(owner[row], sorted=True, return_inverse=True)
        owned = owner[row] >= 0
        selected = selected_mask[row] & owned
        q = quality[row].masked_fill(~owned, 0)
        selected_quality = q.masked_fill(~selected, 0)
        maximum = q.new_zeros(count).scatter_reduce_(0, group, selected_quality, reduce="amax")
        is_maximum = selected & (q == maximum[group])
        winner = torch.full((count,), count, device=owner.device, dtype=torch.long)
        winner.scatter_reduce_(0, group, row_indices.masked_fill(~is_maximum, count), reduce="amin")
        is_winner = row_indices == winner[group]
        second = q.new_zeros(count).scatter_reduce_(
            0, group, selected_quality.masked_fill(is_winner, 0), reduce="amax")
        others = torch.where(is_winner, second[group], maximum[group])
        target[row] = (q - others).clamp_min(0).masked_fill(~owned, 0)
    return target


@torch.no_grad()
def select_trusted_relation(pool, gate, strength=1., num_queries=300):
    """Use the existing soft selector with calibrated, trusted edge evidence."""
    effective = trusted_relations(pool, gate)
    valid = pool["neighbor_valid"] & (effective > 0)
    epsilon = torch.finfo(effective.dtype).eps
    relation_logits = torch.logit(effective.clamp(epsilon, 1 - epsilon))
    return select_relation_soft(pool["score"], relation_logits, pool["neighbor_indices"],
                                valid, strength=strength, num_queries=num_queries)


@torch.no_grad()
def select_conditional_swaps(pool, head, gate, max_swaps=8, remove_candidates=8,
                             incoming_candidates=32, margin=.02, num_queries=300):
    """Replace only for predicted positive net value relative to one remainder.

    Start at native Top300 (the pool prefix). Candidate proposal dimensions are
    vectorized; each round changes at most one slot per image. Removed indices
    cannot re-enter, and all ranking ties use stable candidate-pool order.
    """
    batch, count = pool["state"].shape[:2]
    if not 0 < num_queries <= count or max_swaps < 0:
        raise ValueError("Invalid query count or swap budget")
    if min(remove_candidates, incoming_candidates) < 1 or not math.isfinite(margin) or margin < 0:
        raise ValueError("Proposal counts must be positive and margin finite/nonnegative")
    device = pool["state"].device
    selected = torch.arange(num_queries, device=device)[None].expand(batch, -1).clone()
    if max_swaps == 0 or count == num_queries:
        return selected
    candidate_pool = dict(pool)
    candidate_pool["effective_relation"] = trusted_relations(pool, gate)
    chosen = torch.zeros(batch, count, device=device, dtype=torch.bool)
    chosen.scatter_(1, selected, True)
    banned = torch.zeros_like(chosen)
    active = torch.ones(batch, device=device, dtype=torch.bool)
    rows = torch.arange(batch, device=device)
    removals = min(remove_candidates, num_queries)
    additions = min(incoming_candidates, count - num_queries)
    for _ in range(max_swaps):
        values = head(conditional_features(candidate_pool, chosen))
        old = values.masked_fill(~chosen, torch.inf).argsort(
            dim=1, stable=True)[:, :removals]
        incoming = values.masked_fill(chosen | banned, -torch.inf).argsort(
            dim=1, descending=True, stable=True)[:, :additions]
        valid_incoming = ~(chosen | banned).gather(1, incoming)
        remainder = chosen[:, None].expand(-1, removals, -1).clone()
        remainder.scatter_(2, old[..., None], False)
        proposal_values = head(conditional_features(candidate_pool, remainder))
        old_values = proposal_values.gather(2, old[..., None])
        new_values = proposal_values.gather(2, incoming[:, None].expand(-1, removals, -1))
        gains = (new_values - old_values).masked_fill(~valid_incoming[:, None], -torch.inf)
        best_gain, best_pair = gains.flatten(1).max(1)
        removed = old.gather(1, (best_pair // additions)[:, None]).squeeze(1)
        added = incoming.gather(1, (best_pair % additions)[:, None]).squeeze(1)
        accept = active & (best_gain > margin)
        chosen[rows, removed] &= ~accept
        chosen[rows, added] |= accept
        banned[rows, removed] |= accept
        selected = torch.where((selected == removed[:, None]) & accept[:, None],
                               added[:, None], selected)
        active = accept
    return selected
