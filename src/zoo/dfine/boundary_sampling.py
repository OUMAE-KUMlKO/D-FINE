"""Reuse selected C evidence to move first-layer stride-8 sampling points."""
import math

import torch
from torch import nn


class BoundaryFirstSamplingHead(nn.Module):
    """Predict bounded input-pixel displacements, with an exact zero start."""

    def __init__(self, evidence_dim=32, normal_points=3, num_heads=8,
                 num_points=3, max_pixels=2.0, query_conditioned=False, query_dim=256,
                 tangent_detail=False, along_points=3):
        super().__init__()
        if not math.isfinite(max_pixels) or max_pixels <= 0:
            raise ValueError('max_pixels must be finite and positive')
        self.num_heads = num_heads
        self.num_points = num_points
        self.max_pixels = float(max_pixels)
        width = 4 * normal_points * evidence_dim
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.projection = nn.Linear(width, num_heads * num_points * 2, bias=False)
        nn.init.zeros_(self.projection.weight)
        self.query_conditioned = bool(query_conditioned)
        self.query_norm = nn.LayerNorm(query_dim, elementwise_affine=False) if query_conditioned else None
        self.query_projection = nn.Linear(query_dim, evidence_dim, bias=False) if query_conditioned else None
        if self.query_projection is not None:
            nn.init.zeros_(self.query_projection.weight)
        self.condition_mode = 'normal'
        self.condition_observer = None
        self.tangent_enabled = bool(tangent_detail)
        self.tangent_norm = nn.LayerNorm(width * along_points, elementwise_affine=False) if tangent_detail else None
        self.tangent_projection = nn.Linear(width * along_points, num_heads * num_points * 2,
                                             bias=False) if tangent_detail else None
        if self.tangent_projection is not None:
            nn.init.zeros_(self.tangent_projection.weight)

    def forward(self, evidence, query=None, tangent_detail=None):
        normalized = self.norm(evidence.flatten(2))
        if self.query_conditioned:
            if self.condition_mode not in ('normal', 'off', 'shuffle'):
                raise ValueError('condition_mode must be normal, off, or shuffle')
            original_query = query.detach() if query is not None else None
            condition_query = original_query
            permutation = torch.arange(evidence.shape[1], device=evidence.device)
            gate = evidence.new_ones((*evidence.shape[:2], evidence.shape[-1]))
            if self.condition_mode != 'off':
                if query is None:
                    raise ValueError('query is required for query-conditioned sampling')
                if self.condition_mode == 'shuffle':
                    generator = torch.Generator(device='cpu').manual_seed(0)
                    order = torch.randperm(evidence.shape[1], generator=generator)
                    shuffled = torch.empty_like(order)
                    shuffled[order] = order.roll(1)
                    permutation = shuffled.to(query.device)
                    condition_query = original_query[:, permutation]
                gate = 1 + self.query_projection(self.query_norm(condition_query)).tanh()
                normalized = (normalized.reshape_as(evidence) * gate[:, :, None, None, :]).flatten(2)
            if self.condition_observer is not None:
                self.condition_observer({
                    'mode': self.condition_mode, 'original_query': original_query,
                    'condition_query': condition_query, 'gate': gate, 'permutation': permutation,
                })
        logits = self.projection(normalized)
        if self.tangent_projection is not None and self.tangent_enabled:
            if tangent_detail is None:
                raise ValueError('Tangent detail is required when the tangent sampling term is enabled')
            logits = logits + self.tangent_projection(self.tangent_norm(tangent_detail.flatten(2)))
        delta = self.max_pixels * logits.tanh()
        return delta.reshape(*evidence.shape[:2], self.num_heads, self.num_points, 2)


class BoundaryStateSamplingHead(nn.Module):
    """Condition cached C evidence on the query and reference entering a later layer."""

    def __init__(self, evidence_dim=32, normal_points=3, query_dim=256,
                 hidden_dim=64, num_heads=8, num_points=3, max_pixels=2.):
        super().__init__()
        if not math.isfinite(max_pixels) or max_pixels <= 0:
            raise ValueError('max_pixels must be finite and positive')
        width = 4 * normal_points * evidence_dim
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.query_norm = nn.LayerNorm(query_dim, elementwise_affine=False)
        self.input_projection = nn.Linear(width + query_dim + 8, hidden_dim)
        self.activation = nn.GELU()
        self.projection = nn.Linear(hidden_dim, num_heads * num_points * 2, bias=False)
        nn.init.zeros_(self.projection.weight)
        self.num_heads, self.num_points, self.max_pixels = num_heads, num_points, float(max_pixels)

    @staticmethod
    def geometry(current_boxes, coarse_boxes):
        current, coarse = current_boxes.detach().float(), coarse_boxes.detach().float()
        coarse_size = coarse[..., 2:].clamp_min(1e-6)
        center_change = ((current[..., :2] - coarse[..., :2]) / coarse_size).clamp(-4, 4)
        size_change = (current[..., 2:].clamp_min(1e-6) / coarse_size).log().clamp(-4, 4)
        return torch.cat((current, center_change, size_change), dim=-1)

    def forward(self, evidence, query, current_boxes, coarse_boxes):
        features = torch.cat((self.norm(evidence.flatten(2)),
                              self.query_norm(query.detach()),
                              self.geometry(current_boxes, coarse_boxes).to(evidence.dtype)), dim=-1)
        logits = self.projection(self.activation(self.input_projection(features)))
        delta = self.max_pixels * logits.tanh()
        return delta.reshape(*evidence.shape[:2], self.num_heads, self.num_points, 2)


class BoundaryFirstWeightHead(nn.Module):
    """Redistribute three stride-8 point weights per head from the same C evidence."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(384, elementwise_affine=False)
        self.projection = nn.Linear(384, 24, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, evidence):
        bias = 2 * self.projection(self.norm(evidence.flatten(2))).tanh()
        return bias.reshape(*evidence.shape[:2], 8, 3)
