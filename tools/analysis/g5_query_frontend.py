"""Disposable, torch-only query front end for the frozen G5 preflight.

The archived decoder remains unchanged. Pool supervision belongs to the caller;
only the selected 300 original logits/coarse boxes enter encoder auxiliary loss.
"""

from contextlib import contextmanager
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


def _gather(values, indices):
    return values.gather(1, indices[..., None].expand(-1, -1, values.shape[-1]))


def _head(in_features, hidden_features, out_features, zero=False):
    layers = nn.Sequential(nn.Linear(in_features, hidden_features), nn.GELU(), nn.Linear(hidden_features, out_features))
    if zero:
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
    return layers


class BoundaryQueryFrontEnd(nn.Module):
    """Class Top-M, boundary evidence and bounded local candidate relations.

    The experiment fixes 300 decoder slots, stride-8 evidence, 32-pixel cells,
    and a +/-4 input-pixel boundary probe. These are probe settings, not a final
    detection architecture. Zero final layers preserve the archived initializer.
    """

    num_queries = 300
    feature_stride = 8
    cell_pixels = 32

    def __init__(
        self, hidden_dim=256, num_classes=10, pool_size=1200,
        evidence_dim=32, along=3, normal=3, neighbors=8,
        use_boundary=True, use_relation=True,
    ):
        super().__init__()
        if pool_size < self.num_queries:
            raise ValueError("pool_size must retain all 300 original query candidates")
        if min(evidence_dim, along, normal, neighbors) < 1:
            raise ValueError("Evidence dimensions and sampling/neighbor counts must be positive")
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.pool_size = pool_size
        self.evidence_dim = evidence_dim
        self.along = along
        self.normal = normal
        self.neighbors = neighbors
        self.use_boundary = use_boundary
        self.use_relation = use_relation
        self.projection = nn.Conv2d(hidden_dim, evidence_dim, 1)
        self.boundary_encoder = nn.Linear(4 * normal * evidence_dim, evidence_dim)
        self.semantic_encoder = nn.Linear(hidden_dim, evidence_dim)
        self.class_encoder = nn.Linear(num_classes, evidence_dim)
        self.geometry_encoder = _head(4, evidence_dim, evidence_dim)
        self.fusion = nn.Sequential(nn.LayerNorm(evidence_dim), nn.GELU())
        self.exists_head = _head(evidence_dim, evidence_dim, 1, zero=True)
        self.relation_head = _head(2 * evidence_dim + 4, evidence_dim, 1, zero=True)
        self.representative_head = _head(evidence_dim + 2, evidence_dim, 1, zero=True)
        self.delta_content_head = _head(evidence_dim, evidence_dim, hidden_dim, zero=True)
        self.delta_box_head = _head(evidence_dim, evidence_dim, 4, zero=True)
        self.register_buffer("tangent_positions", torch.linspace(-0.5, 0.5, along) if along > 1 else torch.zeros(1), persistent=False)
        self.register_buffer("normal_offsets", torch.linspace(-4.0, 4.0, normal) if normal > 1 else torch.zeros(1), persistent=False)
        self.register_buffer("cell_offsets", torch.tensor([(x, y) for y in (-1, 0, 1) for x in (-1, 0, 1)]), persistent=False)
        self.last_output = None

    def _pool_indices(self, scores):
        """Preserve native torch.topk tie ordering in the first 300 slots."""
        count = min(self.pool_size, scores.shape[1])
        original = scores.topk(self.num_queries, dim=1).indices
        if count == self.num_queries:
            return original
        original_mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, original, True)
        remaining = scores.masked_fill(original_mask, -torch.inf).topk(count - self.num_queries, dim=1).indices
        return torch.cat((original, remaining), dim=1)

    def _boundary_evidence(self, feature, boxes, image_size):
        height, width = image_size
        # [B, M, 1, 1], with tangent points along the box and normals in pixels.
        cx, cy, bw, bh = [value[..., None, None] for value in boxes.unbind(-1)]
        tangent = self.tangent_positions.to(boxes.dtype)[None, None, :, None]
        offsets = self.normal_offsets.to(boxes.dtype)[None, None, None, :]
        along_y = (cy + tangent * bh).expand(-1, -1, -1, self.normal)
        along_x = (cx + tangent * bw).expand(-1, -1, -1, self.normal)
        left = (cx - bw / 2 - offsets / width).expand(-1, -1, self.along, -1)
        right = (cx + bw / 2 + offsets / width).expand_as(left)
        top = (cy - bh / 2 - offsets / height).expand_as(left)
        bottom = (cy + bh / 2 + offsets / height).expand_as(left)
        # Side order L/R/T/B and outward-normal orientation are retained.
        grid = torch.stack((torch.stack((left, along_y), -1), torch.stack((right, along_y), -1),
                            torch.stack((along_x, top), -1), torch.stack((along_x, bottom), -1)), dim=2)
        batch, count = boxes.shape[:2]
        grid = grid.reshape(batch, count, 4 * self.along * self.normal, 2)
        sampled = F.grid_sample(self.projection(feature), grid * 2 - 1, mode="bilinear", padding_mode="zeros", align_corners=False)
        sampled = sampled.permute(0, 2, 3, 1).reshape(batch, count, 4, self.along, self.normal, self.evidence_dim)
        # Average only the tangent direction; preserve side and normal position.
        return self.boundary_encoder(sampled.mean(3).flatten(2))

    def _local_neighbors(self, boxes, image_size):
        """Find K neighbors without a dense M*M tensor or per-candidate loops.

        Each of nine cells contributes at most K+1 candidates in pool/class
        order; choose the nearest K among those. This bounded approximation is
        intentional: dense cells cannot increase work quadratically.
        """
        height, width = image_size
        cells_x = (width + self.cell_pixels - 1) // self.cell_pixels
        cells_y = (height + self.cell_pixels - 1) // self.cell_pixels
        batch, count = boxes.shape[:2]
        scale = boxes.new_tensor((width, height))
        centers = boxes[..., :2].detach() * scale
        cells = torch.floor(centers / self.cell_pixels).long()
        cells = torch.stack((cells[..., 0].clamp(0, cells_x - 1), cells[..., 1].clamp(0, cells_y - 1)), -1)
        keys = cells[..., 1] * cells_x + cells[..., 0]
        sorted_keys, sorted_indices = keys.sort(dim=1, stable=True)
        adjacent = cells[:, :, None] + self.cell_offsets[None, None]
        cell_valid = ((adjacent[..., 0] >= 0) & (adjacent[..., 0] < cells_x)
                      & (adjacent[..., 1] >= 0) & (adjacent[..., 1] < cells_y))
        adjacent_keys = (adjacent[..., 1] * cells_x + adjacent[..., 0]).reshape(batch, -1).contiguous()
        starts = torch.searchsorted(sorted_keys, adjacent_keys).reshape(batch, count, 9)
        ends = torch.searchsorted(sorted_keys, adjacent_keys, right=True).reshape(batch, count, 9)
        offsets = torch.arange(self.neighbors + 1, device=boxes.device)
        positions = starts[..., None] + offsets
        valid = cell_valid[..., None] & (positions < ends[..., None])
        candidate_ids = sorted_indices.gather(1, positions.clamp(max=count - 1).reshape(batch, -1)).reshape(batch, count, -1)
        valid = valid.reshape(batch, count, -1) & (candidate_ids != torch.arange(count, device=boxes.device)[None, :, None])
        batch_ids = torch.arange(batch, device=boxes.device)[:, None, None]
        candidate_centers = centers[batch_ids, candidate_ids]
        distance = (candidate_centers - centers[:, :, None]).square().sum(-1).masked_fill(~valid, torch.inf)
        selected = distance.topk(self.neighbors, dim=-1, largest=False).indices
        return candidate_ids.gather(-1, selected), valid.gather(-1, selected)

    @staticmethod
    def _relation_summary(relation_logits, neighbor_valid, own_quality, neighbor_quality):
        relation_prob = relation_logits.sigmoid().masked_fill(~neighbor_valid, 0)
        same_instance = relation_prob.sum(-1) / neighbor_valid.sum(-1).clamp(min=1)
        competitor = ((neighbor_quality - own_quality[..., None]).clamp(min=0) * relation_prob).masked_fill(~neighbor_valid, 0).amax(-1)
        return torch.stack((same_instance, competitor), -1)

    def forward(self, memory, logits, anchors_unact, feature, bbox_head, spatial_shapes, *, force_original_selection=False):
        if memory.shape[1] < self.num_queries:
            raise ValueError("At least 300 candidates are required")
        if memory.shape[-1] != self.hidden_dim or logits.shape[-1] != self.num_classes:
            raise ValueError("Candidate memory/logit dimensions do not match the front end")
        if tuple(feature.shape[-2:]) != tuple(spatial_shapes[0]):
            raise ValueError("Boundary evidence must be the encoder's stride-8 feature level")
        image_size = (feature.shape[-2] * self.feature_stride, feature.shape[-1] * self.feature_stride)
        ids = self._pool_indices(logits.amax(-1))
        pool_memory, pool_logits = _gather(memory, ids), _gather(logits, ids)
        anchors_unact = anchors_unact.expand(memory.shape[0], -1, -1)
        coarse_unact = bbox_head(pool_memory) + _gather(anchors_unact, ids)
        boxes = coarse_unact.sigmoid()
        batch, count = ids.shape
        z = self._boundary_evidence(feature, boxes, image_size) if self.use_boundary else pool_memory.new_zeros(batch, count, self.evidence_dim)
        state = self.fusion(self.semantic_encoder(pool_memory) + self.class_encoder(pool_logits.sigmoid()) + self.geometry_encoder(boxes) + z)
        exists_logits = self.exists_head(state).squeeze(-1)
        if self.use_relation:
            neighbor_indices, neighbor_valid = self._local_neighbors(boxes, image_size)
            batch_ids = torch.arange(batch, device=memory.device)[:, None, None]
            neighbor_state, neighbor_boxes = state[batch_ids, neighbor_indices], boxes[batch_ids, neighbor_indices]
            pair = torch.cat((state[:, :, None].expand(-1, -1, self.neighbors, -1), neighbor_state, neighbor_boxes - boxes[:, :, None]), -1)
            relation_logits = self.relation_head(pair).squeeze(-1).masked_fill(~neighbor_valid, 0)
            quality = pool_logits.amax(-1)
            relation_summary = self._relation_summary(relation_logits, neighbor_valid, quality, quality[batch_ids, neighbor_indices])
        else:
            neighbor_indices = torch.zeros(batch, count, self.neighbors, dtype=torch.long, device=memory.device)
            neighbor_valid = torch.zeros_like(neighbor_indices, dtype=torch.bool)
            relation_logits = pool_memory.new_zeros(batch, count, self.neighbors)
            relation_summary = pool_memory.new_zeros(batch, count, 2)
        representative_logits = self.representative_head(torch.cat((state, relation_summary), -1)).squeeze(-1)
        score = pool_logits.amax(-1) + exists_logits + representative_logits
        if force_original_selection:
            selected = torch.arange(self.num_queries, device=memory.device)[None].expand(batch, -1)
        else:
            # Stable sorting preserves native top-300 order for zero score heads.
            selected = score.argsort(dim=1, descending=True, stable=True)[:, :self.num_queries]
        delta_content = self.delta_content_head(state)
        delta_box = self.delta_box_head(state)
        pool = {
            "ids": ids, "memory": pool_memory, "boxes": boxes, "logits": pool_logits, "z": z,
            "exists_logits": exists_logits, "representative_logits": representative_logits,
            "relation_logits": relation_logits, "neighbor_indices": neighbor_indices,
            "neighbor_valid": neighbor_valid, "score": score, "selected_local": selected,
            "delta_content": delta_content, "delta_box": delta_box,
        }
        output = {
            "content": _gather(pool_memory.detach() + delta_content, selected),
            "boxes_unact": _gather(coarse_unact.detach() + delta_box, selected),
            "enc_logits": _gather(pool_logits, selected), "enc_boxes": _gather(boxes, selected),
            "pool": pool,
        }
        self.last_output = output
        return output


@contextmanager
def attach_frontend(model, frontend, force_original_selection=False):
    """Temporarily adapt the archived G5 getter, preserving DN and aux slots.

    The caller owns frontend placement, train/eval mode and optimizer inclusion;
    it is deliberately not registered as a child of the frozen detector.
    """
    decoder = model.decoder
    if decoder.learn_query_content or decoder.query_select_method != "default" or decoder.num_queries != 300:
        raise ValueError("This experiment requires default selection, 300 queries and learn_query_content=False")
    features = []

    def capture_feature(_module, _inputs, output):
        features[:] = [output[0]]

    def get_decoder_input(self, memory, spatial_shapes, denoising_logits=None, denoising_bbox_unact=None):
        if not features:
            raise RuntimeError("Run the encoder before the attached decoder getter")
        if self.training or self.eval_spatial_size is None:
            anchors, valid_mask = self._generate_anchors(spatial_shapes, device=memory.device)
        else:
            anchors, valid_mask = self.anchors, self.valid_mask
        output_memory = self.enc_output(memory * valid_mask.to(memory.dtype))
        output = frontend(output_memory, self.enc_score_head(output_memory), anchors, features[0], self.enc_bbox_head, spatial_shapes,
                          force_original_selection=force_original_selection)
        content, references = output["content"], output["boxes_unact"]
        if denoising_bbox_unact is not None:
            references = torch.cat((denoising_bbox_unact, references), dim=1)
            content = torch.cat((denoising_logits, content), dim=1)
        return content, references, [output["enc_boxes"]] if self.training else [], [output["enc_logits"]] if self.training else []

    sentinel = object()
    previous = decoder.__dict__.get("_get_decoder_input", sentinel)
    handle = model.encoder.register_forward_hook(capture_feature)
    decoder._get_decoder_input = MethodType(get_decoder_input, decoder)
    try:
        yield frontend
    finally:
        handle.remove()
        features.clear()
        if previous is sentinel:
            del decoder._get_decoder_input
        else:
            decoder._get_decoder_input = previous
