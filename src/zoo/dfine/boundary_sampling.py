"""Reuse selected C evidence to move first-layer stride-8 sampling points."""
import math

from torch import nn


class BoundaryFirstSamplingHead(nn.Module):
    """Predict bounded input-pixel displacements, with an exact zero start."""

    def __init__(self, evidence_dim=32, normal_points=3, num_heads=8,
                 num_points=3, max_pixels=2.0):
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

    def forward(self, evidence):
        delta = self.max_pixels * self.projection(self.norm(evidence.flatten(2))).tanh()
        return delta.reshape(*evidence.shape[:2], self.num_heads, self.num_points, 2)
