"""Add centered point-content residuals to the retained single-layer content head."""
import torch
from torch import nn
from torch.nn import functional as F

from tools.query_boundary_content import CapturingAttentionCore
from tools.query_boundary_content_live import BoundaryContentBridge


class PointCapturingAttentionCore(CapturingAttentionCore):
    """Retain native reads before weighting, without changing native reductions."""
    def __init__(self):
        super().__init__()
        self.points = None
        self.attention_weights = None
        self.native_grid_sample_calls = 0

    def __call__(self, value, value_spatial_shapes, sampling_locations,
                 attention_weights, num_points_list, method='default'):
        if method != 'default' or list(num_points_list) != [3, 6, 3]:
            raise ValueError('Expected retained three-scale bilinear attention with [3,6,3] points')
        bs, n_head, channels, _ = value[0].shape
        query_count = sampling_locations.shape[1]
        grids = (2 * sampling_locations - 1).permute(0, 2, 1, 3, 4).flatten(0, 1)
        grids_by_level = grids.split(num_points_list, dim=-2)
        sampled = []
        for level, (height, width) in enumerate(value_spatial_shapes):
            value_l = value[level].reshape(bs * n_head, channels, height, width)
            sampled.append(F.grid_sample(value_l, grids_by_level[level],
                mode='bilinear', padding_mode='zeros', align_corners=False))
        weights = attention_weights.permute(0, 2, 1, 3).reshape(
            bs * n_head, 1, query_count, sum(num_points_list))
        sampled_all = torch.concat(sampled, dim=-1)
        weighted = sampled_all * weights
        output = weighted.sum(-1).reshape(bs, n_head * channels, query_count)
        self.scale_content = torch.stack([
            level.sum(-1).reshape(bs, n_head * channels, query_count).permute(0, 2, 1)
            for level in weighted.split(num_points_list, dim=-1)
        ], dim=2)
        self.scale_mass = torch.stack([
            level.sum(-1) for level in attention_weights.split(num_points_list, dim=-1)
        ], dim=-1)
        self.points = sampled_all.reshape(bs, n_head, channels, query_count,
                                         sum(num_points_list)).permute(0, 3, 1, 4, 2)
        self.attention_weights = attention_weights
        self.native_grid_sample_calls = len(sampled)
        return output.permute(0, 2, 1)


class BoundaryPointContentReconstruction(nn.Module):
    """Compare transformation before/after native-weight pooling with identical parameters."""
    def __init__(self):
        super().__init__()
        self.aggregation_order = 'point'
        self.query_norm = nn.LayerNorm(256, elementwise_affine=False)
        self.evidence_norm = nn.LayerNorm(384, elementwise_affine=False)
        self.point_norm = nn.LayerNorm(32, elementwise_affine=False)
        self.query_condition = nn.Linear(256, 32)
        self.evidence_condition = nn.Linear(384, 32)
        self.condition = nn.Linear(64, 3 * 8 * 8)
        self.content_in = nn.Parameter(torch.empty(3, 8, 32, 8))
        self.content_out = nn.Parameter(torch.zeros(3, 8, 8, 32))
        nn.init.uniform_(self.content_in, -32 ** -.5, 32 ** -.5)

    def forward(self, q, points, attention_weights, evidence):
        if self.aggregation_order not in ('point', 'pooled'):
            raise ValueError('aggregation_order must be point or pooled')
        if (q.ndim != 3 or q.shape[-1] != 256
                or points.shape != (*q.shape[:2], 8, 12, 32)
                or attention_weights.shape != (*q.shape[:2], 8, 12)
                or evidence.shape != (*q.shape[:2], 384)):
            raise ValueError('Expected native q256, C evidence384 and eight heads of twelve points32')
        condition = torch.cat((
            F.gelu(self.query_condition(self.query_norm(q))),
            F.gelu(self.evidence_condition(self.evidence_norm(evidence))),
        ), dim=-1)
        condition = self.condition(condition).reshape(*q.shape[:2], 3, 8, 8)
        pieces = []
        for level, (begin, end) in enumerate(((0, 3), (3, 9), (9, 12))):
            if self.aggregation_order == 'pooled':
                local_weights = attention_weights[..., begin:end]
                mass = local_weights.sum(-1, keepdim=True)
                denominator = torch.where(mass > 0, mass, torch.ones_like(mass))
                pooled = (points[..., begin:end, :] * local_weights[..., None]).sum(-2) / denominator
                projected = torch.einsum('bqhd,hdk->bqhk', self.point_norm(pooled), self.content_in[level])
                local_condition = condition[:, :, level]
                hidden = F.gelu(projected + local_condition) - F.gelu(local_condition)
                transformed = torch.einsum('bqhk,hkd->bqhd', hidden, self.content_out[level])
                pieces.append(mass * transformed)
                continue
            projected = torch.einsum('bqhpd,hdk->bqhpk',
                self.point_norm(points[..., begin:end, :]), self.content_in[level])
            local_condition = condition[:, :, level].unsqueeze(-2)
            hidden = F.gelu(projected + local_condition) - F.gelu(local_condition)
            transformed = torch.einsum('bqhpk,hkd->bqhpd', hidden, self.content_out[level])
            pieces.append((transformed * attention_weights[..., begin:end, None]).sum(-2))
        return sum(pieces).flatten(-2)


class PointContentBridge(BoundaryContentBridge):
    def __init__(self):
        super().__init__()
        self.point_head = BoundaryPointContentReconstruction()
        self.point_enabled = True
        self._capture = PointCapturingAttentionCore()

    def clear(self):
        super().clear()
        self._capture.points = None
        self._capture.attention_weights = None
        self._capture.native_grid_sample_calls = 0

    def reconstruct(self, module, inputs, output):
        # The original hook clears caches in its finally; keep live local references.
        evidence, points = self._evidence, self._capture.points
        weights, calls = self._capture.attention_weights, self._capture.native_grid_sample_calls
        try:
            old_output = super().reconstruct(module, inputs, output)
            dn_queries = output.shape[1] - 300
            ordinary = output[:, dn_queries:]
            if self.enabled and self.point_enabled:
                delta = self.point_head(ordinary, points[:, dn_queries:], weights[:, dn_queries:], evidence)
                updated = old_output[:, dn_queries:] + delta
                result = torch.cat((old_output[:, :dn_queries], updated), dim=1) if dn_queries else updated
            else:
                delta, result = torch.zeros_like(ordinary), old_output
            with torch.no_grad():
                relative = (delta.float().norm(dim=-1)
                            / ordinary.float().norm(dim=-1).clamp_min(1e-12)).mean()
                self.last_stats.update(point_relative_change=relative.detach(),
                    native_grid_sample_calls=calls,
                    dn_exact=torch.equal(result[:, :dn_queries], output[:, :dn_queries]),
                    point_enabled=self.enabled and self.point_enabled)
            return result
        finally:
            self.clear()


def install_boundary_point_content(model):
    """Install before loading retained weights; old head keys remain boundary_content.head.*."""
    if hasattr(model, 'boundary_content'):
        if isinstance(model.boundary_content, PointContentBridge):
            return model.boundary_content
        raise ValueError('Install point content on a model without an existing boundary-content bridge')
    layers = model.decoder.decoder.layers
    attention = layers[0].cross_attn
    if (len(layers) != 6 or attention.method != 'default' or attention.embed_dim != 256
            or attention.num_heads != 8 or attention.head_dim != 32
            or list(attention.num_points_list) != [3, 6, 3]):
        raise ValueError('Expected original six-layer G5 with dim256, heads8 and points[3,6,3]')
    bridge = PointContentBridge().to(device=next(model.parameters()).device)
    model.boundary_content = bridge
    model.frontend.register_forward_hook(bridge.capture_evidence)
    attention.ms_deformable_attn_core = bridge.core
    layers[0].register_forward_hook(bridge.reconstruct)
    return bridge
