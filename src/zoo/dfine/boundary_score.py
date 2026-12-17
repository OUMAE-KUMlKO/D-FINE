"""G5 query selection using boundary evidence and the existing class head."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ...core import register
from .all_layer_strip import DFINEAllLayerStrip
from .query_attention import BoundaryAttentionQueryHead
from .boundary_sampling import BoundaryFirstSamplingHead, BoundaryFirstWeightHead, BoundaryStateSamplingHead
from .g5_query_feedback import G5QueryFeedbackHead


def _gather(values, indices):
    return values.gather(1, indices[..., None].expand(-1, -1, values.shape[-1]))


def _pairwise_iou(anchors, boxes):
    """Broadcast aligned cxcywh boxes to [B, anchors, candidates]."""
    anchor_sizes, sizes = anchors[..., 2:].clamp_min(0), boxes[..., 2:].clamp_min(0)
    lower = torch.maximum((anchors[..., :2] - anchor_sizes / 2)[:, :, None],
                          (boxes[..., :2] - sizes / 2)[:, None])
    upper = torch.minimum((anchors[..., :2] + anchor_sizes / 2)[:, :, None],
                          (boxes[..., :2] + sizes / 2)[:, None])
    intersection = (upper - lower).clamp_min(0).prod(-1)
    union = anchor_sizes.prod(-1)[:, :, None] + sizes.prod(-1)[:, None] - intersection
    return intersection / union.clamp_min(torch.finfo(boxes.dtype).tiny)


@torch.no_grad()
def retained_set_selection(scores, boxes, selected, num_queries=300, strength=.5, iou_threshold=.8):
    """Lower incoming scores using only retained, at-least-as-strong native queries.

    ``selected`` is the unpenalized boundary Top300; native queries occupy the
    pool prefix. Native anchors are never penalized, so every anchor remains
    selected. Incoming or discarded native queries cannot suppress others.
    All pair geometry is computed together in [B,Q,N], without iterative NMS.
    """
    if (scores.ndim != 2 or boxes.shape != (*scores.shape, 4)
            or selected.shape != (scores.shape[0], num_queries) or selected.dtype != torch.long
            or not 0 < num_queries <= scores.shape[1]):
        raise ValueError("Expected scores[B,N], boxes[B,N,4] and selected Long[B,Q]")
    if not math.isfinite(strength) or strength < 0 or not math.isfinite(iou_threshold) or not 0 <= iou_threshold < 1:
        raise ValueError("Penalty must be nonnegative and IoU threshold must be in [0,1)")
    scores, boxes = scores.detach().float(), boxes.detach().float()
    penalty = torch.zeros_like(scores)
    if strength == 0:
        return selected, penalty
    anchors = _gather(boxes, selected)
    anchor_scores = scores.gather(1, selected)
    iou = _pairwise_iou(anchors, boxes)
    eligible = ((selected < num_queries)[:, :, None]
                & (anchor_scores[:, :, None] >= scores[:, None]) & (iou >= iou_threshold))
    maximum = iou.masked_fill(~eligible, 0).amax(dim=1)
    penalty = strength * ((maximum - iou_threshold) / (1 - iou_threshold)).clamp(0, 1)
    penalty[:, :num_queries] = 0
    selected_new = (scores - penalty).argsort(dim=1, descending=True, stable=True)[:, :num_queries]
    return selected_new, penalty


@torch.no_grad()
def _representative_mask(scores, boxes, selected, num_queries=300, iou_threshold=.8):
    """Selected candidates without a higher-ranked cross-set IoU neighbor.

    Returns Bool[B,Q] in ``selected`` order. Ties use the smaller original pool
    index, matching stable score sorting. This is a local-peak test, not a
    greedy suppression pass: a non-peak never becomes an anchor later.
    """
    scores, boxes = scores.detach().float(), boxes.detach().float()
    selected_boxes = _gather(boxes, selected)
    selected_scores = scores.gather(1, selected)
    iou = _pairwise_iou(selected_boxes, selected_boxes)
    native = selected < num_queries
    cross_set = native[:, :, None] != native[:, None, :]
    higher = ((selected_scores[:, :, None] > selected_scores[:, None, :])
              | ((selected_scores[:, :, None] == selected_scores[:, None, :])
                 & (selected[:, :, None] < selected[:, None, :])))
    return ~(cross_set & higher & (iou >= iou_threshold)).any(dim=1)


@torch.no_grad()
def representative_set_selection(scores, boxes, selected, num_queries=300, strength=.5, iou_threshold=.8):
    """Use retained cross-set local peaks to softly lower redundant candidates.

    Native peaks may suppress incoming candidates and incoming peaks may
    suppress native candidates. Peaks remain unpenalized and therefore stay
    selected. No scores, boxes, or supervised logits are modified in place.
    """
    if (scores.ndim != 2 or boxes.shape != (*scores.shape, 4)
            or selected.shape != (scores.shape[0], num_queries) or selected.dtype != torch.long
            or not 0 < num_queries <= scores.shape[1]):
        raise ValueError("Expected scores[B,N], boxes[B,N,4] and selected Long[B,Q]")
    if not math.isfinite(strength) or strength < 0 or not math.isfinite(iou_threshold) or not 0 <= iou_threshold < 1:
        raise ValueError("Penalty must be nonnegative and IoU threshold must be in [0,1)")
    scores, boxes = scores.detach().float(), boxes.detach().float()
    penalty = torch.zeros_like(scores)
    if strength == 0:
        return selected, penalty
    representatives = _representative_mask(scores, boxes, selected, num_queries, iou_threshold)
    anchor_scores = scores.gather(1, selected)
    target_indices = torch.arange(scores.shape[1], device=scores.device)[None, None, :]
    cross_set = (selected < num_queries)[:, :, None] != (target_indices < num_queries)
    higher = ((anchor_scores[:, :, None] > scores[:, None])
              | ((anchor_scores[:, :, None] == scores[:, None]) & (selected[:, :, None] < target_indices)))
    iou = _pairwise_iou(_gather(boxes, selected), boxes)
    eligible = representatives[:, :, None] & cross_set & higher & (iou >= iou_threshold)
    maximum = iou.masked_fill(~eligible, 0).amax(dim=1)
    penalty = strength * ((maximum - iou_threshold) / (1 - iou_threshold)).clamp(0, 1)
    penalty.scatter_(1, selected, penalty.gather(1, selected).masked_fill(representatives, 0))
    selected_new = (scores - penalty).argsort(dim=1, descending=True, stable=True)[:, :num_queries]
    return selected_new, penalty


class QueryConditionedContentHead(nn.Module):
    """Use selected query content to gate its boundary evidence."""

    def __init__(self, evidence_dim, hidden_dim, spatial_dim=0, spatial_residual=False):
        super().__init__()
        if spatial_residual and not spatial_dim:
            raise ValueError('Spatial residual requires spatial evidence')
        # Match the unconditional head's construction order and RNG stream.
        self.evidence_norm = nn.LayerNorm(evidence_dim)
        self.input_projection = nn.Linear(evidence_dim, 32)
        self.activation = nn.GELU()
        self.output_projection = nn.Linear(32, hidden_dim)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.query_gate = nn.Linear(hidden_dim, 32)
        nn.init.zeros_(self.query_gate.weight)
        nn.init.zeros_(self.query_gate.bias)
        self.spatial_projection = None
        if spatial_dim:
            self.spatial_projection = nn.Linear(spatial_dim, 32, bias=False)
            nn.init.zeros_(self.spatial_projection.weight)
        self.spatial_residual_projection = None
        if spatial_residual:
            self.spatial_residual_projection = nn.Linear(32, hidden_dim, bias=False)
            nn.init.zeros_(self.spatial_residual_projection.weight)

    def forward(self, evidence_flat, query, spatial_flat=None):
        hidden = self.input_projection(self.evidence_norm(evidence_flat))
        base = hidden
        if self.spatial_projection is not None:
            if spatial_flat is None:
                raise ValueError('Spatial content projection requires spatial evidence')
            spatial = F.layer_norm(spatial_flat, (self.spatial_projection.in_features,))
            hidden = hidden + self.spatial_projection(spatial)
        hidden = self.activation(hidden)
        gate = 2 * self.query_gate(self.query_norm(query)).sigmoid()
        content = self.output_projection(hidden * gate)
        if self.spatial_residual_projection is not None:
            # Keep the trained full head; the added spatial increment bypasses its gate.
            delta = hidden - F.gelu(base, approximate=self.activation.approximate)
            content = content + self.spatial_residual_projection(delta)
        return content


class BoundaryScoreFrontEnd(nn.Module):
    """Score a native Top-1200 pool while preserving original query values.

    Four 3x3 boundary bands use stride-8 evidence and +/-4 input pixels.
    The existing class head reads a zero-initialized boundary residual only
    for scoring. An optional independent head adds selected boundary evidence
    to detached decoder content; initial boxes remain detached and unchanged.
    """

    num_queries = 300
    feature_stride = 8

    def __init__(
        self, hidden_dim=256, num_classes=10, pool_size=1200,
        evidence_dim=32, along=3, normal=3, use_boundary_score=True,
        selection_penalty=0., selection_iou_threshold=.8, selection_mode='retained',
        query_conditioned=False, use_query_content=False, content_query_conditioned=False,
        detach_content_evidence=True, content_spatial_mode='none', content_spatial_residual=False,
        content_attention=False, content_attention_value_source='evidence', content_attention_fixed_mass=None,
        export_boundary_evidence=False,
        export_boundary_spatial=False,
    ):
        super().__init__()
        if pool_size < self.num_queries:
            raise ValueError("pool_size must retain all 300 original query candidates")
        if min(evidence_dim, along, normal) < 1:
            raise ValueError("Evidence dimensions and sampling counts must be positive")
        if (not math.isfinite(selection_penalty) or selection_penalty < 0
                or not math.isfinite(selection_iou_threshold) or not 0 <= selection_iou_threshold < 1):
            raise ValueError("Penalty must be nonnegative and IoU threshold must be in [0,1)")
        if selection_mode not in ('retained', 'representative'):
            raise ValueError("selection_mode must be retained or representative")
        if content_attention and (not use_query_content or content_query_conditioned
                                  or content_spatial_mode != 'none' or content_spatial_residual
                                  or query_conditioned):
            raise ValueError('content_attention requires use_query_content and excludes legacy content/scoring modes')
        if content_attention_value_source not in ('evidence', 'feature'):
            raise ValueError('content_attention_value_source must be evidence or feature')
        if content_attention_value_source == 'feature' and not content_attention:
            raise ValueError('Feature attention values require content_attention=True')
        if content_attention_fixed_mass is not None:
            if not content_attention:
                raise ValueError('Fixed boundary mass requires content_attention=True')
            if not math.isfinite(content_attention_fixed_mass) or not 0 < content_attention_fixed_mass < 1:
                raise ValueError('content_attention_fixed_mass must be a finite value in (0, 1)')
        if content_query_conditioned and not use_query_content:
            raise ValueError("content_query_conditioned requires use_query_content=True")
        if content_spatial_mode not in ('none', 'mean', 'centered'):
            raise ValueError('content_spatial_mode must be none, mean or centered')
        if content_spatial_mode != 'none' and (
                not use_query_content or not content_query_conditioned or query_conditioned):
            raise ValueError('Spatial content requires a conditioned content head and unconditioned scoring')
        if content_spatial_residual and content_spatial_mode != 'centered':
            raise ValueError('Spatial residual requires content_spatial_mode=centered')
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.pool_size = pool_size
        self.evidence_dim = evidence_dim
        self.along = along
        self.normal = normal
        self.use_boundary_score = use_boundary_score
        self.export_boundary_evidence = bool(export_boundary_evidence)
        self.export_boundary_spatial = bool(export_boundary_spatial)
        if (self.export_boundary_evidence or self.export_boundary_spatial) and not use_boundary_score:
            raise ValueError('Selected boundary evidence requires the C boundary scoring front end')
        self.query_conditioned = query_conditioned
        self.content_query_conditioned = bool(content_query_conditioned)
        self.detach_content_evidence = bool(detach_content_evidence)
        self.content_spatial_mode = content_spatial_mode
        self.content_spatial_residual = bool(content_spatial_residual)
        self.content_attention = bool(content_attention)
        self.content_attention_value_source = content_attention_value_source
        self.content_attention_fixed_mass = (None if content_attention_fixed_mass is None
                                             else float(content_attention_fixed_mass))
        self.content_enabled = use_query_content
        self.selection_penalty = float(selection_penalty)
        self.selection_iou_threshold = float(selection_iou_threshold)
        self.selection_mode = selection_mode
        self.projection = self.boundary_encoder = self.fusion = self.delta_projection = None
        self.query_gate = None
        self.content_head = None
        if use_boundary_score or use_query_content:
            self.projection = nn.Conv2d(hidden_dim, evidence_dim, 1)
        if use_boundary_score:
            self.boundary_encoder = nn.Linear(4 * normal * evidence_dim, evidence_dim)
            self.fusion = nn.Sequential(nn.LayerNorm(evidence_dim), nn.GELU())
            self.delta_projection = nn.Linear(evidence_dim, hidden_dim)
            nn.init.zeros_(self.delta_projection.weight)
            nn.init.zeros_(self.delta_projection.bias)
            # Construct after every existing layer to preserve their RNG stream.
            if query_conditioned:
                self.query_gate = nn.Linear(hidden_dim, evidence_dim)
                nn.init.zeros_(self.query_gate.weight)
                nn.init.zeros_(self.query_gate.bias)
        if use_query_content:
            content_dim = 4 * normal * evidence_dim
            if content_attention:
                value_dim = hidden_dim if content_attention_value_source == 'feature' else evidence_dim
                self.content_head = BoundaryAttentionQueryHead(
                    hidden_dim, evidence_dim, along, normal, value_dim=value_dim,
                    fixed_boundary_mass=self.content_attention_fixed_mass)
            elif content_query_conditioned:
                spatial_dim = content_dim * along if content_spatial_mode != 'none' else 0
                self.content_head = QueryConditionedContentHead(
                    content_dim, hidden_dim, spatial_dim, spatial_residual=self.content_spatial_residual)
            else:
                self.content_head = nn.Sequential(
                    nn.LayerNorm(content_dim), nn.Linear(content_dim, 32),
                    nn.GELU(), nn.Linear(32, hidden_dim),
                )
                nn.init.zeros_(self.content_head[-1].weight)
                nn.init.zeros_(self.content_head[-1].bias)
        self.register_buffer("tangent_positions", torch.linspace(-.5, .5, along) if along > 1
                             else torch.zeros(1), persistent=False)
        self.register_buffer("normal_offsets", torch.linspace(-4., 4., normal) if normal > 1
                             else torch.zeros(1), persistent=False)

    def _pool_indices(self, scores):
        """Keep the native torch.topk ordering, including ties, in the prefix."""
        count = min(self.pool_size, scores.shape[1])
        original = scores.topk(self.num_queries, dim=1).indices
        if count == self.num_queries:
            return original
        original_mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, original, True)
        remaining = scores.masked_fill(original_mask, -torch.inf).topk(count - self.num_queries, dim=1).indices
        return torch.cat((original, remaining), dim=1)

    def _boundary_evidence(self, feature, boxes, image_size, pool_memory=None):
        """Preserve the original encoded-evidence interface."""
        evidence = self._structured_boundary_evidence(feature, boxes, image_size, pool_memory)
        return self.boundary_encoder(evidence.flatten(2))

    def _boundary_grid(self, boxes, image_size):
        """Use identical input-pixel coordinates for scoring keys and feature values."""
        height, width = image_size
        cx, cy, bw, bh = [value[..., None, None] for value in boxes.unbind(-1)]
        tangent = self.tangent_positions.to(boxes.dtype)[None, None, :, None]
        offsets = self.normal_offsets.to(boxes.dtype)[None, None, None, :]
        along_y = (cy + tangent * bh).expand(-1, -1, -1, self.normal)
        along_x = (cx + tangent * bw).expand(-1, -1, -1, self.normal)
        left = (cx - bw / 2 - offsets / width).expand(-1, -1, self.along, -1)
        right = (cx + bw / 2 + offsets / width).expand_as(left)
        top = (cy - bh / 2 - offsets / height).expand_as(left)
        bottom = (cy + bh / 2 + offsets / height).expand_as(left)
        # Preserve L/R/T/B order and outward normals; pool only tangent samples.
        grid = torch.stack((torch.stack((left, along_y), -1), torch.stack((right, along_y), -1),
                            torch.stack((along_x, top), -1), torch.stack((along_x, bottom), -1)), dim=2)
        batch, count = boxes.shape[:2]
        valid = ((grid >= 0) & (grid <= 1)).all(-1)
        grid = grid.reshape(batch, count, 4 * self.along * self.normal, 2)
        return grid, valid

    def _structured_boundary_evidence(self, feature, boxes, image_size, pool_memory=None,
                                      return_samples=False):
        grid, valid = self._boundary_grid(boxes, image_size)
        batch, count = boxes.shape[:2]
        sampled = F.grid_sample(self.projection(feature), grid * 2 - 1, mode="bilinear",
                                padding_mode="zeros", align_corners=False)
        sampled = sampled.permute(0, 2, 3, 1).reshape(batch, count, 4, self.along, self.normal, self.evidence_dim)
        sampled = sampled * valid[..., None]
        evidence = sampled.sum(3) / valid.sum(3).clamp(min=1)[..., None]
        if self.query_gate is not None:
            if pool_memory is None:
                raise ValueError("Candidate memory is required for query-conditioned boundary evidence")
            gate = 2 * self.query_gate(pool_memory.detach()).sigmoid()
            evidence = evidence * gate[:, :, None, None, :]
        return (evidence, sampled, valid) if return_samples else evidence

    def forward(self, memory, logits, anchors_unact, feature, bbox_head, score_head, spatial_shapes):
        if memory.shape[1] < self.num_queries:
            raise ValueError("At least 300 candidates are required")
        if memory.shape[-1] != self.hidden_dim or logits.shape[-1] != self.num_classes:
            raise ValueError("Candidate memory/logit dimensions do not match the front end")
        if tuple(feature.shape[-2:]) != tuple(spatial_shapes[0]):
            raise ValueError("Boundary evidence must be the encoder's stride-8 feature level")
        ids = self._pool_indices(logits.amax(-1))
        pool_memory, base_logits = _gather(memory, ids), _gather(logits, ids)
        anchors_unact = anchors_unact.expand(memory.shape[0], -1, -1)
        coarse_unact = bbox_head(pool_memory) + _gather(anchors_unact, ids)
        boxes = coarse_unact.sigmoid()
        structured_evidence = None
        spatial_samples = spatial_valid = None
        if self.use_boundary_score or self.content_head is not None:
            image_size = (feature.shape[-2] * self.feature_stride, feature.shape[-1] * self.feature_stride)
            if self.content_spatial_mode == 'none' and not self.content_attention and not self.export_boundary_spatial:
                structured_evidence = self._structured_boundary_evidence(
                    feature, boxes.detach(), image_size, pool_memory=pool_memory)
            else:
                structured_evidence, spatial_samples, spatial_valid = self._structured_boundary_evidence(
                    feature, boxes.detach(), image_size, pool_memory=pool_memory, return_samples=True)
        if self.use_boundary_score:
            evidence = self.boundary_encoder(structured_evidence.flatten(2))
            fused_evidence = self.fusion(evidence)
            boundary_delta = self.delta_projection(fused_evidence)
            # Preserve the original logits exactly at zero initialization.
            pool_logits = base_logits + F.linear(boundary_delta, score_head.weight, bias=None)
        else:
            boundary_delta = torch.zeros_like(pool_memory)
            pool_logits = base_logits
        scores = pool_logits.amax(-1)
        if getattr(self, 'rank_by_native_class', False):
            scores = pool_logits.gather(-1, base_logits.argmax(-1, keepdim=True)).squeeze(-1)
        quality_rank_head = getattr(self, 'quality_rank_head', None)
        if quality_rank_head is not None and quality_rank_head.enabled:
            rank_input = pool_logits if quality_rank_head.class_aware else scores
            head_evidence = (structured_evidence.flatten(2)
                             if getattr(quality_rank_head, 'raw_evidence', False) else fused_evidence)
            ranked = quality_rank_head(rank_input, head_evidence, pool_memory)
            scores = ranked.amax(-1) if quality_rank_head.class_aware else ranked
        selected = scores.argsort(dim=1, descending=True, stable=True)[:, :self.num_queries]
        penalty = torch.zeros_like(scores, dtype=torch.float32)
        if self.use_boundary_score and self.selection_penalty > 0:
            selector = representative_set_selection if self.selection_mode == 'representative' else retained_set_selection
            selected, penalty = selector(
                scores, boxes, selected, num_queries=self.num_queries,
                strength=self.selection_penalty, iou_threshold=self.selection_iou_threshold,
            )
        pool = {
            "ids": ids, "memory": pool_memory, "boxes": boxes, "coarse_unact": coarse_unact,
            "base_logits": base_logits, "logits": pool_logits,
            "selected_local": selected, "boundary_delta": boundary_delta,
            "selection_penalty": penalty, "selection_scores": scores.detach().float() - penalty,
        }
        if self.export_boundary_evidence:
            pool['selected_boundary_evidence'] = _gather(structured_evidence.flatten(2), selected).reshape(
                memory.shape[0], self.num_queries, 4, self.normal, self.evidence_dim)
        if self.export_boundary_spatial:
            pool['selected_boundary_samples'] = _gather(spatial_samples.flatten(2), selected).reshape(
                memory.shape[0], self.num_queries, 4, self.along, self.normal, self.evidence_dim)
            pool['selected_boundary_valid'] = _gather(spatial_valid.flatten(2), selected).reshape(
                memory.shape[0], self.num_queries, 4, self.along, self.normal)
        content = _gather(pool_memory, selected).detach()
        if self.content_attention:
            samples = _gather(spatial_samples.flatten(2), selected).reshape(
                memory.shape[0], self.num_queries, 4, self.along, self.normal, self.evidence_dim)
            valid = _gather(spatial_valid.flatten(2), selected).reshape(
                memory.shape[0], self.num_queries, 4, self.along, self.normal)
            if self.detach_content_evidence:
                samples = samples.detach()
            value_samples = samples if self.content_attention_value_source == 'evidence' else None
            original = content
            if self.content_enabled:
                if self.content_attention_value_source == 'feature':
                    grid, _ = self._boundary_grid(_gather(boxes, selected).detach(), image_size)
                    value_samples = F.grid_sample(feature, grid * 2 - 1, mode="bilinear",
                                                  padding_mode="zeros", align_corners=False)
                    value_samples = value_samples.permute(0, 2, 3, 1).reshape(
                        memory.shape[0], self.num_queries, 4, self.along, self.normal, self.hidden_dim)
                    value_samples = value_samples * valid[..., None]
                    if self.detach_content_evidence:
                        value_samples = value_samples.detach()
                    content, weights = self.content_head(original, samples, valid, value_samples=value_samples)
                else:
                    content, weights = self.content_head(original, samples, valid)
            else:
                weights = torch.zeros((*content.shape[:2], 1 + 4 * self.along * self.normal),
                                      dtype=torch.float32, device=content.device)
                weights[..., 0] = 1
            pool.update(content_original=original, content_attention_weights=weights,
                        content_attention_samples=samples, content_attention_valid=valid,
                        content_attention_value_samples=value_samples,
                        content_delta=content - original)
        elif self.content_head is not None:
            selected_evidence = _gather(structured_evidence.flatten(2), selected).reshape(
                memory.shape[0], self.num_queries, 4, self.normal, self.evidence_dim)
            selected_spatial = None
            if self.content_spatial_mode == 'mean':
                selected_spatial = selected_evidence.unsqueeze(3).expand(
                    -1, -1, -1, self.along, -1, -1).flatten(2)
            elif self.content_spatial_mode == 'centered':
                samples = _gather(spatial_samples.flatten(2), selected).reshape(
                    memory.shape[0], self.num_queries, 4, self.along, self.normal, self.evidence_dim)
                valid = _gather(spatial_valid.flatten(2), selected).reshape(
                    memory.shape[0], self.num_queries, 4, self.along, self.normal)
                selected_spatial = ((samples - selected_evidence.unsqueeze(3)) * valid[..., None]).flatten(2)
            if self.detach_content_evidence:
                selected_evidence = selected_evidence.detach()
                if selected_spatial is not None:
                    selected_spatial = selected_spatial.detach()
            if not self.content_enabled:
                content_delta = torch.zeros_like(content)
            elif self.content_query_conditioned:
                content_delta = self.content_head(selected_evidence.flatten(2), content, selected_spatial)
            else:
                content_delta = self.content_head(selected_evidence.flatten(2))
            content = content + content_delta
            pool.update(content_delta=content_delta, selected_evidence=selected_evidence)
            if selected_spatial is not None:
                pool['content_spatial_evidence'] = selected_spatial
        return {
            "content": content,
            "boxes_unact": _gather(coarse_unact, selected).detach(),
            "enc_logits": pool_logits, "enc_boxes": boxes, "pool": pool,
        }


@register()
class DFINEBoundaryScore(DFINEAllLayerStrip):
    """Six-layer G5 with shared-classifier boundary scores and 300 queries."""

    __inject__ = ['backbone', 'encoder', 'decoder']

    def __init__(
        self, backbone, encoder, decoder, feature_level=0, hidden_dim=64,
        num_points=5, kernel_size=3, offset_pixels=1.0, query_chunk_size=32,
        checkpoint_strips=True, normal_points=3, normal_kernel_size=1,
        use_log_prior=True, query_fusion="concat", query_pool_size=1200,
        query_evidence_dim=32, query_along=3, query_normal=3, use_boundary_score=True,
        selection_penalty=0., selection_iou_threshold=.8, selection_mode='retained',
        query_conditioned=False, use_query_content=False, content_query_conditioned=False,
        detach_content_evidence=True, content_spatial_mode='none', content_spatial_residual=False,
        content_attention=False, content_attention_value_source='evidence', content_attention_fixed_mass=None,
        first_sampling=False, first_sampling_max_pixels=2.0,
        second_sampling=False, second_sampling_max_pixels=2.0,
        second_sampling_stateful=False,
        first_sampling_query_conditioned=False,
        first_weighting=False,
        first_sampling_tangent_detail=False,
        g5_query_feedback=False,
    ):
        if decoder.num_queries != 300 or decoder.num_layers != 6:
            raise ValueError('Boundary score requires the six-layer, 300-query G5 decoder')
        if decoder.learn_query_content or decoder.query_select_method != 'default':
            raise ValueError('Boundary score requires default selection and learn_query_content=False')
        if first_sampling and (not use_boundary_score or use_query_content or query_conditioned
                               or selection_penalty != 0):
            raise ValueError('First sampling requires original C selection and no content head')
        if second_sampling and (not first_sampling or content_attention):
            raise ValueError('Second sampling requires first sampling and no content attention')
        if second_sampling_stateful and not second_sampling:
            raise ValueError('State-conditioned sampling requires second sampling')
        if g5_query_feedback and (not first_sampling or second_sampling or content_attention):
            raise ValueError('G5 query feedback requires first sampling without second sampling or content attention')
        if first_weighting and not first_sampling:
            raise ValueError('First weighting requires first sampling')
        if first_sampling_tangent_detail and (not first_sampling or first_sampling_query_conditioned
                                               or second_sampling or first_weighting):
            raise ValueError('Tangent detail requires first sampling without query conditioning, second sampling or weighting')
        if first_sampling:
            first_attention = decoder.decoder.layers[0].cross_attn
            if (decoder.feat_strides[0] != 8 or first_attention.method != 'default'
                    or first_attention.num_heads != 8 or first_attention.num_points_list[0] != 3):
                raise ValueError('First sampling requires differentiable stride-8 attention with 8 heads and 3 points')
        if second_sampling:
            second_attention = decoder.decoder.layers[1].cross_attn
            if (second_attention.method != 'default' or second_attention.num_heads != 8
                    or second_attention.num_points_list[0] != 3):
                raise ValueError('Second sampling requires differentiable stride-8 attention with 8 heads and 3 points')
        super().__init__(
            backbone, encoder, decoder, feature_level=feature_level, hidden_dim=hidden_dim,
            num_points=num_points, kernel_size=kernel_size, offset_pixels=offset_pixels,
            query_chunk_size=query_chunk_size, checkpoint_strips=checkpoint_strips,
            normal_points=normal_points, normal_kernel_size=normal_kernel_size,
            use_log_prior=use_log_prior, query_fusion=query_fusion,
        )
        self.detach_content_evidence = bool(detach_content_evidence)
        self.frontend = BoundaryScoreFrontEnd(
            hidden_dim=decoder.hidden_dim, num_classes=decoder.num_classes,
            pool_size=query_pool_size, evidence_dim=query_evidence_dim,
            along=query_along, normal=query_normal, use_boundary_score=use_boundary_score,
            selection_penalty=selection_penalty, selection_iou_threshold=selection_iou_threshold,
            selection_mode=selection_mode,
            query_conditioned=query_conditioned,
            use_query_content=use_query_content,
            content_query_conditioned=content_query_conditioned,
            detach_content_evidence=self.detach_content_evidence,
            content_spatial_mode=content_spatial_mode,
            content_spatial_residual=content_spatial_residual,
            content_attention=content_attention,
            content_attention_value_source=content_attention_value_source,
            content_attention_fixed_mass=content_attention_fixed_mass,
            export_boundary_evidence=first_sampling,
            export_boundary_spatial=first_sampling_tangent_detail,
        )
        self.first_sampling_enabled = bool(first_sampling)
        self.first_sampling_observer = None
        self.first_sampling_head = (BoundaryFirstSamplingHead(
            evidence_dim=query_evidence_dim, normal_points=query_normal,
            max_pixels=first_sampling_max_pixels,
            query_conditioned=first_sampling_query_conditioned, query_dim=decoder.hidden_dim,
            tangent_detail=first_sampling_tangent_detail, along_points=query_along,
        ) if first_sampling else None)
        self.second_sampling_enabled = bool(second_sampling)
        self.second_sampling_stateful = bool(second_sampling_stateful)
        self.second_sampling_observer = None
        second_head_class = BoundaryStateSamplingHead if second_sampling_stateful else BoundaryFirstSamplingHead
        second_head_kwargs = {'query_dim': decoder.hidden_dim} if second_sampling_stateful else {}
        self.second_sampling_head = (second_head_class(
            evidence_dim=query_evidence_dim, normal_points=query_normal,
            max_pixels=second_sampling_max_pixels, **second_head_kwargs,
        ) if second_sampling else None)
        self.first_weight_enabled = bool(first_weighting)
        self.first_weight_head = BoundaryFirstWeightHead() if first_weighting else None
        self.g5_query_feedback_enabled = bool(g5_query_feedback)
        self.g5_query_feedback_observer = None
        self.g5_query_feedback_head = (G5QueryFeedbackHead(
            query_dim=decoder.hidden_dim, token_dim=hidden_dim,
        ) if g5_query_feedback else None)

    def forward(self, images, targets=None):
        features = self.encoder(self.backbone(images))
        if self.feature_level >= len(features):
            raise ValueError('feature_level is outside the Encoder output list')
        selected_indices = None
        sampling_offsets = None
        second_sampling_offsets = None
        second_sampling_inputs = None
        weight_bias = None

        def initialize(memory, logits, anchors, bbox_head, spatial_shapes):
            nonlocal selected_indices, sampling_offsets, second_sampling_offsets, second_sampling_inputs, weight_bias
            initialized = self.frontend(
                memory, logits, anchors, features[0], bbox_head,
                self.decoder.enc_score_head, spatial_shapes,
            )
            selected_indices = initialized['pool']['selected_local']
            if self.first_sampling_head is not None:
                evidence = initialized['pool']['selected_boundary_evidence']
                tangent_detail = None
                if self.first_sampling_head.tangent_projection is not None:
                    samples = initialized['pool']['selected_boundary_samples']
                    valid = initialized['pool']['selected_boundary_valid']
                    tangent_detail = (samples - evidence.unsqueeze(3)) * valid[..., None]
                if self.first_sampling_enabled:
                    if tangent_detail is not None:
                        delta_pixels = self.first_sampling_head(evidence, tangent_detail=tangent_detail)
                    else:
                        delta_pixels = (self.first_sampling_head(evidence, initialized['content'])
                            if self.first_sampling_head.query_conditioned else self.first_sampling_head(evidence))
                else:
                    delta_pixels = evidence.new_zeros((*evidence.shape[:2], 8, 3, 2))
                # Convert once to input-image units, independently of coarse-box size.
                sampling_offsets = delta_pixels.float() / delta_pixels.new_tensor(
                    [images.shape[-1], images.shape[-2]], dtype=torch.float32)
                if self.first_weight_head is not None:
                    weight_bias = (self.first_weight_head(evidence) if self.first_weight_enabled
                                   else evidence.new_zeros((*evidence.shape[:2], 8, 3)))
                if self.first_sampling_observer is not None:
                    sampling_input = {
                        'evidence': evidence, 'delta_pixels': delta_pixels,
                        'content': initialized['content'], 'boxes_unact': initialized['boxes_unact'],
                        'selected_indices': selected_indices, 'input_size': images.shape[-2:],
                    }
                    if self.first_weight_head is not None:
                        sampling_input['weight_bias'] = weight_bias
                    if tangent_detail is not None:
                        sampling_input['tangent_detail'] = tangent_detail
                    self.first_sampling_observer('sampling_input', sampling_input)
                if self.second_sampling_head is not None and self.second_sampling_stateful:
                    second_sampling_inputs = (evidence, initialized['content'], initialized['boxes_unact'])
                elif self.second_sampling_head is not None:
                    second_delta_pixels = (self.second_sampling_head(evidence)
                        if self.second_sampling_enabled else evidence.new_zeros((*evidence.shape[:2], 8, 3, 2)))
                    second_sampling_offsets = second_delta_pixels.float() / second_delta_pixels.new_tensor(
                        [images.shape[-1], images.shape[-2]], dtype=torch.float32)
                    if self.second_sampling_observer is not None:
                        self.second_sampling_observer('sampling_input', {
                            'evidence': evidence, 'delta_pixels': second_delta_pixels,
                            'content': initialized['content'], 'boxes_unact': initialized['boxes_unact'],
                            'selected_indices': selected_indices, 'input_size': images.shape[-2:],
                        })
            return initialized

        def second_sampling_refiner(current_query, current_boxes, num_denoising):
            evidence, content, coarse_unact = second_sampling_inputs
            query = current_query[:, num_denoising:].detach()
            boxes = current_boxes[:, num_denoising:].detach()
            coarse_boxes = coarse_unact.detach().sigmoid()
            delta_pixels = (self.second_sampling_head(evidence, query, boxes, coarse_boxes)
                if self.second_sampling_enabled else evidence.new_zeros((*evidence.shape[:2], 8, 3, 2)))
            offsets = delta_pixels.float() / delta_pixels.new_tensor(
                [images.shape[-1], images.shape[-2]], dtype=torch.float32)
            if self.second_sampling_observer is not None:
                self.second_sampling_observer('sampling_input', {
                    'evidence': evidence, 'delta_pixels': delta_pixels,
                    'content': content, 'boxes_unact': coarse_unact,
                    'selected_indices': selected_indices, 'input_size': images.shape[-2:],
                    'current_query': query, 'current_boxes': boxes, 'coarse_boxes': coarse_boxes,
                })
            if num_denoising:
                offsets = torch.cat((offsets.new_zeros((offsets.shape[0], num_denoising,
                                                       *offsets.shape[2:])), offsets), dim=1)
            return offsets

        feedback_tokens = feedback_token_valid = None

        def refine(layer_index, queries, boxes, distribution):
            nonlocal feedback_tokens, feedback_token_valid
            export = layer_index == 0 and self.g5_query_feedback_head is not None
            result = self.refiner(
                layer_index, features[self.feature_level], queries, boxes,
                images.shape[-2:], distribution, self.checkpoint_strips,
                return_boundary_tokens=export,
            )
            if export:
                corners, tokens, feedback_token_valid = result
                feedback_tokens = tokens.detach()
                return corners
            return result

        def feedback_query(query, num_denoising):
            original = query[:, num_denoising:]
            if self.g5_query_feedback_enabled:
                updated, attention = self.g5_query_feedback_head(
                    original, feedback_tokens, feedback_token_valid, return_attention=True,
                )
            else:
                updated, attention = original, None
            if self.g5_query_feedback_observer is not None:
                self.g5_query_feedback_observer({
                    'original_query': original, 'updated_query': updated,
                    'tokens': feedback_tokens, 'attention': attention,
                    'token_valid': feedback_token_valid,
                })
            return torch.cat((query[:, :num_denoising], updated), dim=1) if num_denoising else updated

        # Targets are passed only to the decoder's native denoising mechanism.
        sampling_kwargs = {}
        if self.first_sampling_head is not None:
            sampling_kwargs = {
                'first_sampling_provider': lambda: sampling_offsets,
                'first_sampling_observer': self.first_sampling_observer,
            }
        if self.second_sampling_head is not None:
            sampling_kwargs.update(
                second_sampling_provider=None if self.second_sampling_stateful else lambda: second_sampling_offsets,
                second_sampling_refiner=second_sampling_refiner if self.second_sampling_stateful else None,
                second_sampling_observer=self.second_sampling_observer,
            )
        if self.first_weight_head is not None:
            sampling_kwargs['first_weight_provider'] = lambda: weight_bias
        if self.g5_query_feedback_head is not None:
            sampling_kwargs['g5_query_feedback'] = feedback_query
        output = self.decoder(features, targets, distribution_refiner=refine,
                              query_initializer=initialize, **sampling_kwargs)
        if self.training:
            output.setdefault('enc_meta', {})['selected_indices'] = selected_indices
        return output
