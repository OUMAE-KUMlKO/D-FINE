"""Direct query reconstruction from its semantic token and local boundary tokens."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class BoundaryAttentionQueryHead(nn.Module):
    """Single-head QKV attention with an identity semantic value and no residual."""

    def __init__(self, hidden_dim=256, evidence_dim=32, along=3, normal=3, key_dim=32,
                 value_dim=None, fixed_boundary_mass=None):
        super().__init__()
        if fixed_boundary_mass is not None and (
                not math.isfinite(fixed_boundary_mass) or not 0 < fixed_boundary_mass < 1):
            raise ValueError('fixed_boundary_mass must be None or a finite value in (0, 1)')
        self.fixed_boundary_mass = None if fixed_boundary_mass is None else float(fixed_boundary_mass)
        self.query_projection = nn.Linear(hidden_dim, key_dim, bias=False)
        self.key_projection = nn.Linear(evidence_dim, key_dim, bias=False)
        self.value_projection = nn.Linear(evidence_dim if value_dim is None else value_dim,
                                          hidden_dim, bias=False)
        nn.init.zeros_(self.key_projection.weight)
        self.side_position = nn.Parameter(torch.zeros(4, key_dim))
        self.along_position = nn.Parameter(torch.zeros(along, key_dim))
        self.normal_position = nn.Parameter(torch.zeros(normal, key_dim))
        self.semantic_bias = nn.Parameter(torch.tensor(math.log(99.)),
                                          requires_grad=fixed_boundary_mass is None)

    def forward(self, query, samples, valid, value_samples=None):
        """Return content [B,Q,D] and FP32 weights [B,Q,1+4*along*normal]."""
        normalized = F.layer_norm(samples.masked_fill(~valid[..., None], 0),
                                  (self.key_projection.in_features,))
        projected_query = self.query_projection(F.layer_norm(query, (query.shape[-1],)))
        keys = (self.key_projection(normalized)
                + self.side_position[:, None, None, :]
                + self.along_position[None, :, None, :]
                + self.normal_position[None, None, :, :]).flatten(2, 4)
        if value_samples is None:
            if self.value_projection.in_features != samples.shape[-1]:
                raise ValueError('Separate value_samples are required for the configured value_dim')
            normalized_values = normalized
        else:
            normalized_values = F.layer_norm(value_samples.masked_fill(~valid[..., None], 0),
                                             (self.value_projection.in_features,))
        values = self.value_projection(normalized_values).flatten(2, 4)
        valid = valid.flatten(2)
        boundary_logits = ((projected_query[:, :, None] * keys).sum(-1)
                           / math.sqrt(self.query_projection.out_features)).float()
        boundary_logits = boundary_logits.masked_fill(~valid, -torch.inf)
        if self.fixed_boundary_mass is None:
            semantic_logits = valid.sum(-1).clamp_min(1).float().log() + self.semantic_bias.float()
            weights = torch.cat((semantic_logits[..., None], boundary_logits), -1).softmax(-1)
        else:
            has_valid = valid.any(-1)
            # Avoid softmax(all -inf); the fallback row receives zero boundary mass.
            probabilities = boundary_logits.masked_fill(~has_valid[..., None], 0).softmax(-1)
            mass = has_valid.to(boundary_logits.dtype) * self.fixed_boundary_mass
            weights = torch.cat(((1 - mass)[..., None], probabilities * mass[..., None]), -1)
        content = (weights[..., :1] * query
                   + (weights[..., 1:, None] * values).sum(2)).to(query.dtype)
        # An entirely invalid boundary must preserve the original query exactly.
        content = torch.where(valid.any(-1)[..., None], content, query)
        return content, weights
