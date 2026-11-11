"""Train the existing tiny relation MLP and use it without changing base scores."""

import math

import torch
from torch import nn

from .g5_relation_soft_selection import select_relation_soft


class RelationProbeHead(nn.Module):
    """Native 68->32->1 relation head, with 2,241 trainable parameters."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(68, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, pool):
        state, boxes = pool["state"], pool["boxes"]
        valid = pool["neighbor_valid"]
        indices = pool["neighbor_indices"].masked_fill(~valid, 0)
        batch, _, neighbors = indices.shape
        rows = torch.arange(batch, device=indices.device)[:, None, None]
        pair = torch.cat((state[:, :, None].expand(-1, -1, neighbors, -1),
                          state[rows, indices], boxes[rows, indices] - boxes[:, :, None]), -1)
        return self.net(pair).squeeze(-1).masked_fill(~valid, 0)


@torch.no_grad()
def reference_trust(pool, gate):
    """Check reference confidence; this mask must not directly filter candidate i."""
    return ((pool["exists_logits"].sigmoid() >= gate.get("reference_exists_threshold", .5))
            & (pool["logits"].sigmoid().amax(-1)
               >= gate.get("reference_class_threshold", .05)))


@torch.no_grad()
def select_relation_probe(pool, relation_logits, gate, strength=1., num_queries=300):
    """Apply directed i->selected j evidence using original probabilities.

    Only j must pass the foreground gate. Neither scores nor model predictions
    are mutated, GT is never read, and disabling the gate restores stable
    representative TopK exactly.
    """
    if not gate.get("enabled", False):
        return select_relation_soft(pool["score"], relation_logits,
                                    pool["neighbor_indices"], pool["neighbor_valid"],
                                    strength=0., num_queries=num_queries)
    threshold = float(gate["relation_threshold"])
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("relation_threshold must be in [0,1]")
    valid = pool["neighbor_valid"]
    indices = pool["neighbor_indices"].masked_fill(~valid, 0)
    batch, count, _ = indices.shape
    trusted = reference_trust(pool, gate)
    trusted_neighbors = trusted.gather(1, indices.reshape(batch, -1)).reshape_as(indices)
    selected_evidence = (valid & trusted_neighbors
                         & (indices != torch.arange(count, device=indices.device)[None, :, None])
                         & (relation_logits.sigmoid() >= threshold))
    return select_relation_soft(pool["score"], relation_logits, pool["neighbor_indices"],
                                selected_evidence, strength=strength, num_queries=num_queries)
