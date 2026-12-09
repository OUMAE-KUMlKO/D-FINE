"""Reuse G5 candidate features to update the query entering decoder layer two."""
import math

import torch
from torch import nn


def pool_boundary_tokens(features, logits, candidate_valid, query_valid):
    """Posterior mean per edge, conditioned on valid sampled candidates."""
    valid = (candidate_valid & query_valid[..., None, None]
             & torch.isfinite(logits) & torch.isfinite(features).all(-1))
    # Masking before softmax equals posterior re-normalization and avoids
    # underflow if the original posterior mass on sampled candidates is tiny.
    weights = logits.masked_fill(~valid, torch.finfo(logits.dtype).min).softmax(-1)
    weights = weights * valid
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
    safe_features = torch.where(valid[..., None], features, torch.zeros_like(features))
    return (safe_features * weights[..., None]).sum(-2), valid.any(-1)


class G5QueryFeedbackHead(nn.Module):
    """Four-edge local cross-attention with an identity-compatible output."""

    def __init__(self, query_dim=256, token_dim=64, attention_dim=64, num_heads=4):
        super().__init__()
        if attention_dim % num_heads:
            raise ValueError('attention_dim must be divisible by num_heads')
        self.num_heads = num_heads
        self.head_dim = attention_dim // num_heads
        self.query_norm = nn.LayerNorm(query_dim, elementwise_affine=False)
        self.token_norm = nn.LayerNorm(token_dim, elementwise_affine=False)
        self.query_projection = nn.Linear(query_dim, attention_dim, bias=False)
        self.key_projection = nn.Linear(token_dim, attention_dim, bias=False)
        self.value_projection = nn.Linear(token_dim, attention_dim, bias=False)
        self.output_projection = nn.Linear(attention_dim, query_dim, bias=False)
        self.edge_embedding = nn.Embedding(4, attention_dim)
        nn.init.normal_(self.edge_embedding.weight, std=.02)
        nn.init.zeros_(self.output_projection.weight)

    def forward(self, query, tokens, token_valid, return_attention=False):
        token = self.token_norm(tokens)
        q = self.query_projection(self.query_norm(query)).unflatten(-1, (self.num_heads, self.head_dim))
        keys = self.key_projection(token) + self.edge_embedding.weight.to(token.dtype)
        keys = keys.unflatten(-1, (self.num_heads, self.head_dim)).transpose(-3, -2)
        values = self.value_projection(token).unflatten(-1, (self.num_heads, self.head_dim)).transpose(-3, -2)
        logits = (q.unsqueeze(-2) * keys).sum(-1) / math.sqrt(self.head_dim)
        valid = token_valid.unsqueeze(-2)
        attention = logits.masked_fill(~valid, torch.finfo(logits.dtype).min).softmax(-1) * valid
        attention = attention / attention.sum(-1, keepdim=True).clamp_min(torch.finfo(attention.dtype).tiny)
        context = (attention.unsqueeze(-1) * values).sum(-2).flatten(-2)
        updated = query + self.output_projection(context)
        return (updated, attention) if return_attention else updated
