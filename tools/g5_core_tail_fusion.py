"""Reversible fusion of G5's complete post-sampling FP32 inference tail.

Install this context BEFORE wide/shared/fixed/decode contexts, then install
encoder deployment fusion last. Their head wrappers must capture our forward
so that shared evidence and decoded-box capture remain active. Sampling,
geometry, source validation, scalar fallback and zero-loss caching retain
their existing Python boundaries. No source-package import is performed here:
the actual frozen head module is resolved from each loaded head's class.

The default eager core permits exact CPU comparison. ``compile_core=True``
uses one lazy fullgraph/dynamic torch.compile callable; compilation failures
propagate. This does not promise one CUDA kernel. Logical fused operation
counts are separate from the native module/decode wrappers they bypass.
"""

from copy import deepcopy
import sys

import torch
from torch import nn
from torch.nn import functional as F


def _tensor_tail(evidence, query, original, positions, prior, candidate_valid,
                 input_valid, refs, support, scale, zero, query_weight,
                 query_bias, edge_weight, score1_weight, score1_bias,
                 score2_weight, score2_bias):
    """Original channel-gate/no-log-prior math, without wrapped module calls."""
    n, _, k, _ = evidence.shape
    safe_query = torch.where(input_valid[:, None], query, torch.zeros_like(query))
    safe_boxes = torch.where(input_valid[:, None], original,
                             original.new_tensor([0, 0, 1, 1]))
    query_features = F.linear(safe_query, query_weight, query_bias)
    query_features = query_features[:, None, None].expand(n, 4, k, -1)
    edge_features = F.embedding(torch.arange(4, device=query.device), edge_weight)
    edge_features = edge_features[None, :, None].expand(n, 4, k, -1)
    edges = torch.cat((safe_boxes[:, :2] - safe_boxes[:, 2:] / 2,
                       safe_boxes[:, :2] + safe_boxes[:, 2:] / 2), -1)
    normal_scale = safe_boxes[:, 2:].repeat(1, 2)
    offsets = ((positions - edges[..., None]) / normal_scale[..., None]).nan_to_num(
        nan=0.0, posinf=0.0, neginf=0.0)
    gated = evidence * (1.0 + query_features.tanh())
    inputs = torch.cat((gated, edge_features, offsets[..., None]), -1)
    delta = F.linear(F.relu(F.linear(inputs, score1_weight, score1_bias)),
                     score2_weight, score2_bias).squeeze(-1)
    correction_valid = candidate_valid & input_valid[:, None, None]
    calibrated = prior + torch.where(correction_valid, delta, torch.zeros_like(delta)) + zero
    safe_refs = torch.where(input_valid[:, None], refs, torch.zeros_like(refs))
    probabilities = F.softmax(calibrated.reshape(-1, k), dim=1)
    distances = F.linear(probabilities, support.to(probabilities.device)).reshape(n, 4)
    # Same operation order as dfine_utils.distance2bbox and box_xyxy_to_cxcywh.
    scale = scale.abs()
    x1 = safe_refs[..., 0] - (0.5 * scale + distances[..., 0]) * (safe_refs[..., 2] / scale)
    y1 = safe_refs[..., 1] - (0.5 * scale + distances[..., 1]) * (safe_refs[..., 3] / scale)
    x2 = safe_refs[..., 0] + (0.5 * scale + distances[..., 2]) * (safe_refs[..., 2] / scale)
    y2 = safe_refs[..., 1] + (0.5 * scale + distances[..., 3]) * (safe_refs[..., 3] / scale)
    decoded = torch.stack(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), -1)
    valid = input_valid & torch.isfinite(decoded).all(-1) & (decoded[:, 2:] > 0).all(-1)
    refined = torch.where(valid[:, None], decoded, original) + zero
    return calibrated, refined, valid


def restoration_stamp(model):
    return tuple(head.forward for head in model.refiner.heads)


class G5CoreTailFusion:
    _owner = None

    def __init__(self, model, compile_core=False, backend='inductor'):
        self.model = model
        self.heads = tuple(model.refiner.heads)
        self.compile_core = bool(compile_core)
        self.backend = backend
        self._restores = []
        self._config = None
        self._core = _tensor_tail
        self.stats = dict(compile_core=self.compile_core, backend=backend,
            fullgraph=True, dynamic=True,
            layers=[dict(core_calls=0, fused_query_projection=0,
                         fused_score_head=0, fused_head_decode=0, bypasses=0)
                    for _ in self.heads])

    def report(self):
        return deepcopy(self.stats)

    def _eligible(self, head, feature_map, queries, pred_boxes, distribution,
                  return_boundary_tokens):
        if (self.model.training or self.model.refiner.training or head.training
                or torch.is_grad_enabled() or torch.is_autocast_enabled()
                or torch.is_autocast_cpu_enabled() or return_boundary_tokens
                or head.query_fusion != 'channel_gate' or head.use_log_prior):
            return False
        if not isinstance(distribution, dict):
            return False
        tensors = (feature_map, queries, pred_boxes, distribution.get('pred_corners'),
                   distribution.get('ref_points'))
        if any(not isinstance(value, torch.Tensor) or value.dtype != torch.float32
               for value in tensors):
            return False
        if queries.ndim != 3 or queries.shape[1] == 0:
            return False
        if (type(head.query_projection) is not nn.Linear
                or type(head.edge_embedding) is not nn.Embedding
                or type(head.score_head) is not nn.Sequential
                or len(head.score_head) != 3
                or type(head.score_head[0]) is not nn.Linear
                or type(head.score_head[1]) is not nn.ReLU
                or type(head.score_head[2]) is not nn.Linear):
            return False
        modules = (head.query_projection, head.edge_embedding, head.score_head,
                   *head.score_head)
        # Functional calls must not silently bypass user-installed module hooks.
        if any(module._forward_hooks or module._forward_pre_hooks for module in modules):
            return False
        parameters = (head.query_projection.weight, head.edge_embedding.weight,
                      head.score_head[0].weight, head.score_head[2].weight)
        return all(value.dtype == torch.float32 and value.device == feature_map.device
                   for value in parameters)

    def _forward(self, head, module, feature_map, queries, pred_boxes, image_size,
                 distribution):
        # Explicit original forward prefix: all helper lookups remain dynamic
        # so contexts installed after this one can wrap geometry/encoding/cache.
        if feature_map.ndim != 4 or feature_map.shape[1] != head.in_channels:
            raise ValueError('feature_map must have shape [B, in_channels, H, W].')
        if queries.ndim != 3 or queries.shape[-1] != head.query_dim:
            raise ValueError('queries must have shape [B, Q, query_dim].')
        batch_size, query_count = queries.shape[:2]
        if len(feature_map) != batch_size or pred_boxes.shape != (batch_size, query_count, 4):
            raise ValueError('Features, queries, and boxes must share batch/query dimensions.')
        if any(value.device != feature_map.device for value in (queries, pred_boxes)):
            raise ValueError('Features, queries, and boxes must share a device.')
        required = {'pred_corners', 'ref_points', 'up', 'reg_scale'}
        if required - set(distribution):
            raise ValueError(f'distribution must contain {sorted(required)}')
        corners, refs = distribution['pred_corners'], distribution['ref_points']
        if corners.ndim != 3 or corners.shape[:2] != (batch_size, query_count):
            raise ValueError('pred_corners must have shape [B, Q, 4 * K].')
        if refs.shape != (batch_size, query_count, 4):
            raise ValueError('ref_points must have shape [B, Q, 4].')
        n = batch_size * query_count
        flat_distribution = dict(pred_corners=corners.reshape(n, corners.shape[-1]),
            ref_points=refs.reshape(n, 4), up=distribution['up'],
            reg_scale=distribution['reg_scale'])
        with torch.autocast(device_type=feature_map.device.type, enabled=False):
            original = pred_boxes.detach().float().reshape(n, 4)
            query_input = queries.detach() if head.detach_inputs else queries
            source_input = feature_map.detach() if head.detach_inputs else feature_map
            corner_input = corners.detach() if head.detach_inputs else corners
            query, source = query_input.float().reshape(n, head.query_dim), source_input.float()
            positions, _, distribution_valid = module.PredictionStripHead._distribution_geometry(
                flat_distribution, n, feature_map.device,
                return_probabilities=not (
                    getattr(head, '_omit_geometry_probabilities', False)
                    and not head.training and not torch.is_grad_enabled()))
            grid, point_valid, candidate_valid = module.PredictionStripHead._candidate_grid(
                head, positions, original, distribution_valid, image_size)
            k = positions.shape[-1]
            logits = corner_input.to(device=feature_map.device, dtype=torch.float32).reshape(n, 4, k)
            logits_finite = torch.isfinite(logits).flatten(1).all(-1)
            prior = torch.where(logits_finite[:, None, None], logits, torch.zeros_like(logits))
            feature_finite = module._source_finite(source)
            input_valid = (
                distribution_valid & candidate_valid.any(-1).all(-1)
                & torch.isfinite(original).all(-1) & (original[:, 2:] > 0).all(-1)
                & torch.isfinite(query).all(-1)
                & feature_finite.repeat_interleave(query_count))
            zero = head.zero_loss()
            source = module._sanitize_source(source)
            batch_indices = torch.arange(batch_size, device=feature_map.device).repeat_interleave(query_count)
            evidence = module.encode_distribution_candidates(
                head.projection(source), grid, point_valid, batch_indices,
                head.strip_encoder, head.edge_fusion, head.hidden_dim,
                head.num_points, head.query_chunk_size)
            # Keep the original all-invalid scalar fallback (including malformed
            # scalar tensors), instead of assuming every image has a valid row.
            if bool(input_valid.any()):
                up = torch.as_tensor(distribution['up'], device=feature_map.device).detach().float().reshape(-1)
                scale = torch.as_tensor(distribution['reg_scale'], device=feature_map.device).detach().float().reshape(-1)
            else:
                up, scale = original.new_tensor([0.5]), original.new_tensor([4.0])
            support = module.weighting_function(k - 1, up, scale)
            flat_refs = refs.detach().to(device=feature_map.device, dtype=torch.float32).reshape(n, 4)
            calibrated, refined, valid = self._core(
                evidence, query, original, positions, prior, candidate_valid,
                input_valid, flat_refs, support, scale, zero,
                head.query_projection.weight, head.query_projection.bias,
                head.edge_embedding.weight, head.score_head[0].weight,
                head.score_head[0].bias, head.score_head[2].weight, head.score_head[2].bias)
            return dict(pred_boxes=refined.reshape(batch_size, query_count, 4),
                refinement_mask=valid.reshape(batch_size, query_count),
                input_valid=input_valid.reshape(batch_size, query_count),
                calibrated_corners=calibrated.reshape(batch_size, query_count, 4, k),
                candidate_positions=positions.reshape(batch_size, query_count, 4, k),
                candidate_valid=candidate_valid.reshape(batch_size, query_count, 4, k))

    def _wrapper(self, head, index):
        original = head.forward
        module = sys.modules[type(head).__module__]

        def forward(feature_map, queries, pred_boxes, image_size, distribution,
                    return_boundary_tokens=False):
            row = self.stats['layers'][index]
            if not self._eligible(head, feature_map, queries, pred_boxes,
                                  distribution, return_boundary_tokens):
                row['bypasses'] += 1
                return original(feature_map, queries, pred_boxes, image_size,
                                distribution, return_boundary_tokens=return_boundary_tokens)
            result = self._forward(head, module, feature_map, queries, pred_boxes,
                                   image_size, distribution)
            for counter in ('core_calls', 'fused_query_projection', 'fused_score_head',
                            'fused_head_decode'):
                row[counter] += 1
            return result
        return forward

    def __enter__(self):
        if G5CoreTailFusion._owner is not None:
            raise RuntimeError('Only one G5CoreTailFusion context may be active')
        # Previously installed wrappers hold bound-method references; replacing
        # them here would silently remove shared-cache/decode-capture boundaries.
        if any('forward' in vars(head) for head in self.heads):
            raise RuntimeError('Install G5CoreTailFusion before other head runtime contexts')
        G5CoreTailFusion._owner = self
        try:
            if self.compile_core:
                import torch._dynamo
                self._config = torch._dynamo.config.patch(suppress_errors=False)
                self._config.__enter__()
                self._core = torch.compile(_tensor_tail, backend=self.backend,
                                           fullgraph=True, dynamic=True)
            for index, head in enumerate(self.heads):
                self._restores.append((head, head.forward))
                head.forward = self._wrapper(head, index)
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        while self._restores:
            head, _ = self._restores.pop()
            delattr(head, 'forward')
        self._core = _tensor_tail
        if self._config is not None:
            self._config.__exit__(exc_type, exc_value, traceback)
            self._config = None
        if G5CoreTailFusion._owner is self:
            G5CoreTailFusion._owner = None
        return False
