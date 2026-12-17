"""Experimental G5 evidence encoder with one wide strip per query edge.

Enter WideBandEvidence before G5CacheDiagnostic in shared_evidence mode so
the first-layer wide-band result is reused by the remaining layers. The
original convolution weights are reused, but their normal-axis step and the
padding at each original candidate patch boundary can differ.
"""

from copy import deepcopy
import math
import sys

import torch
import torch.nn.functional as F


def _band_geometry(grid, point_valid, image_size, step_px, vertical, outward):
    x, y = grid.unbind(-1)
    axis = vertical[None, :, None, None, None]
    normal = torch.where(axis, x, y) * outward[None, :, None, None, None]
    tangent = torch.where(axis, y, x)

    # For an axis-aligned box, each normal coordinate repeats over all
    # tangent rows and each tangent coordinate repeats over all columns.
    # Ignore invalid placeholders when recovering these coordinates.
    targets = normal.masked_fill(~point_valid, torch.inf).amin(dim=3)
    target_valid = point_valid.any(dim=3)
    tangent = tangent.masked_fill(~point_valid, -torch.inf).amax(dim=(2, 4))
    tangent_valid = tangent.isfinite()
    tangent = tangent.masked_fill(~tangent_valid, 0)

    band_start = targets.amin(dim=(2, 3))
    edge_valid = band_start.isfinite()
    band_start = band_start.masked_fill(~edge_valid, 0)
    band_end = targets.masked_fill(~target_valid, -torch.inf).amax(dim=(2, 3))
    band_end = band_end.masked_fill(~edge_valid, 0)
    span = band_end - band_start
    height, width = image_size
    pixels_per_unit = torch.where(vertical, width / 2, height / 2)
    lengths = (span * pixels_per_unit / step_px).ceil().long() + 1
    # A zero-span band still has one column. Its readout index is zero.
    targets = torch.where(target_valid, targets, band_start[..., None, None])
    target_fraction = (targets - band_start[..., None, None]) / torch.where(
        span > 0, span, torch.ones_like(span)
    )[..., None, None]
    return (band_start, span, lengths, tangent, tangent_valid, target_fraction, target_valid)


def _readout_features(pooled, target_fraction, target_valid, interval_count):
    """Gather the unchanged seven normal samples for the candidate GEMM."""
    patch_count = pooled.shape[0]
    normal_points = target_fraction.shape[-1]
    last_column = interval_count.reshape(patch_count, 1)
    readout = target_fraction.reshape(patch_count, -1).clamp(0, 1) * last_column
    left = readout.long()
    right = (left + 1).minimum(last_column)
    left_features = pooled.gather(2, left[:, None, :].expand(-1, pooled.shape[1], -1))
    right_features = pooled.gather(2, right[:, None, :].expand(-1, pooled.shape[1], -1))
    features = torch.lerp(left_features, right_features, (readout - left)[:, None, :])
    features = features.masked_fill(~target_valid.reshape(patch_count, 1, -1), 0)
    return features.transpose(1, 2).reshape(-1, normal_points * pooled.shape[1])


def _encode_chunk(image, geometry, width, strip_encoder, edge_fusion, hidden_dim,
                  vertical, outward):
    band_start, span, lengths, tangent, tangent_valid, target_fraction, target_valid = geometry
    row_count, edge_count, candidate_count, normal_points = target_fraction.shape
    tangent_points = tangent.shape[-1]
    patch_count = row_count * edge_count

    columns = torch.arange(width, device=image.device)
    interval_count = lengths - 1
    fractions = (columns / interval_count.clamp_min(1)[..., None]).clamp_max(1)
    normal = band_start[..., None] + span[..., None] * fractions
    normal = normal * outward[None, :, None]
    normal = normal[..., None, :].expand(-1, -1, tangent_points, -1)
    tangent = tangent[..., None].expand(-1, -1, -1, width)
    axis = vertical[None, :, None, None]
    grid = torch.stack((torch.where(axis, normal, tangent),
                        torch.where(axis, tangent, normal)), dim=-1)
    valid = tangent_valid[..., None] & (columns < lengths[..., None])[..., None, :]
    grid = grid.masked_fill(~valid[..., None], 0)
    sampled = F.grid_sample(
        image, grid.reshape(1, -1, width, 2), mode="bilinear",
        padding_mode="border", align_corners=False,
    ).reshape(image.shape[1], patch_count, tangent_points, width).permute(1, 0, 2, 3)
    sampled = sampled.masked_fill(~valid.reshape(patch_count, 1, tangent_points, width), 0)
    encoded = strip_encoder(sampled)

    # The valid tangent rows of these axis-aligned strips are shared by
    # every valid normal column, so pool before linear readout.
    if encoded.shape[2] == tangent_points:
        tangent_mask = tangent_valid.reshape(patch_count, 1, tangent_points, 1)
        pooled = encoded.masked_fill(~tangent_mask, 0).sum(dim=2)
        pooled = pooled / tangent_mask.sum(dim=2).clamp_min(1)
    elif encoded.shape[2] == 1:
        # The experimental early-pooling encoder already applies the valid
        # tangent mask, including zeroing edges with no valid tangent rows.
        pooled = encoded.squeeze(2)
    else:
        raise ValueError("Expected original tangent rows or one pre-pooled row")
    features = _readout_features(pooled, target_fraction, target_valid, interval_count)
    return edge_fusion(features).reshape(row_count, edge_count, candidate_count, hidden_dim)


def encode_wide_band(
    projected, grid, point_valid, batch_indices, strip_encoder, edge_fusion,
    hidden_dim, num_points, query_chunk_size, *, step_px, image_size,
    fallback_encode, buckets=(32, 64, 128), stats=None, wide_chunk_size=32,
):
    """Encode one band per edge, with oversized queries using the G5 encoder."""
    if type(wide_chunk_size) is not int or wide_chunk_size < 1:
        raise ValueError("wide_chunk_size must be a positive integer")
    n, edge_count, candidate_count = grid.shape[:3]
    result = projected.new_zeros((n, edge_count, candidate_count, hidden_dim))
    if stats is not None:
        stats["encode_calls"] += 1
        stats["total_queries"] += n
        stats["fallback_chunk_size"] = query_chunk_size
    if not n:
        return result

    # Edges are left, top, right, bottom. Candidate columns already run
    # inside to outside, so orient the wide-band columns the same way.
    edges = torch.arange(edge_count, device=grid.device)
    vertical = edges.remainder(2) == 0
    outward = torch.where(edges < 2, -1, 1)
    geometry = _band_geometry(grid, point_valid, image_size, step_px, vertical, outward)
    _, _, lengths, _, tangent_valid, _, _ = geometry
    bucket_indices = torch.bucketize(lengths.amax(dim=1), lengths.new_tensor(buckets))
    fallback = bucket_indices == len(buckets)
    fallback_group = len(projected) * len(buckets)
    groups = (batch_indices * len(buckets) + bucket_indices).masked_fill(fallback, fallback_group)
    # One short device-to-host transfer supplies all group boundaries. Use a
    # stable sort so the original encoder receives fallback rows in order.
    order = groups.argsort(stable=True)
    boundaries = torch.arange(1, fallback_group + 2, device=grid.device)
    ends = torch.searchsorted(groups[order], boundaries).tolist()
    start = 0
    for group, end in enumerate(ends[:-1]):
        if start == end:
            continue
        image_index, bucket_index = divmod(group, len(buckets))
        width = buckets[bucket_index]
        image = projected[image_index:image_index + 1]
        for offset in range(start, end, wide_chunk_size):
            rows = order[offset:min(end, offset + wide_chunk_size)]
            band = _encode_chunk(image, tuple(value[rows] for value in geometry), width,
                                 strip_encoder, edge_fusion, hidden_dim, vertical, outward)
            result.index_copy_(0, rows, band)
        if stats is not None:
            stats["bucket_queries"][str(width)] += end - start
            stats["padded_points"] += (end - start) * edge_count * num_points * width
        start = end

    fallback_rows = order[start:]
    if len(fallback_rows):
        encoded = fallback_encode(
            projected, grid[fallback_rows], point_valid[fallback_rows],
            batch_indices[fallback_rows], strip_encoder, edge_fusion,
            hidden_dim, num_points, query_chunk_size,
        )
        result.index_copy_(0, fallback_rows, encoded)
    if stats is not None:
        stats["encoded_queries"] += n - len(fallback_rows)
        stats["fallback_queries"] += len(fallback_rows)
        stats["fallback_points"] += (
            len(fallback_rows) * edge_count * candidate_count * num_points * grid.shape[-2]
        )
        if stats["encoded_points"] is not None:
            points = lengths * tangent_valid.sum(dim=-1)
            stats["encoded_points"] += int(points.masked_fill(fallback[:, None], 0).sum().item())
    return result


class WideBandEvidence:
    """Temporarily substitute the wide-band encoder for this model's heads.

    image_size is the input (height, width) in pixels, before feature
    projection. collect_stats=False skips the exact valid-point reduction and
    its device synchronization while retaining shape-based counters.
    wide_chunk_size controls the wide-band batches within each bucket.
    """

    _owner = None

    def __init__(self, model, step_px, buckets=(32, 64, 128), image_size=(640, 640),
                 collect_stats=True, wide_chunk_size=32):
        if not math.isfinite(step_px) or step_px <= 0:
            raise ValueError("step_px must be finite and positive")
        if type(wide_chunk_size) is not int or wide_chunk_size < 1:
            raise ValueError("wide_chunk_size must be a positive integer")
        buckets = tuple(buckets)
        if (not buckets or any(type(width) is not int or width < 1 for width in buckets)
                or tuple(sorted(set(buckets))) != buckets):
            raise ValueError("buckets must contain increasing positive integer widths")
        if len(image_size) != 2 or min(image_size) <= 0:
            raise ValueError("image_size must contain positive (height, width)")
        self.model = model
        self.heads = tuple(model.refiner.heads)
        self.step_px = float(step_px)
        self.buckets = buckets
        self.image_size = tuple(image_size)
        self.wide_chunk_size = wide_chunk_size
        self.stats = {
            "step_px": self.step_px, "buckets": list(buckets), "image_size": list(image_size),
            "wide_chunk_size": wide_chunk_size, "fallback_chunk_size": None,
            "forwards": 0, "encode_calls": 0, "total_queries": 0, "encoded_queries": 0,
            "fallback_queries": 0, "bucket_queries": {str(width): 0 for width in buckets},
            "encoded_points": 0 if collect_stats else None, "padded_points": 0,
            "fallback_points": 0,
        }
        self._restores = []

    def report(self):
        """Return an independent, JSON-serializable snapshot."""
        return deepcopy(self.stats)

    def _replace(self, owner, name, value):
        existed = name in vars(owner)
        previous = vars(owner).get(name)
        setattr(owner, name, value)
        self._restores.append((owner, name, existed, previous))

    def __enter__(self):
        if WideBandEvidence._owner is not None:
            raise RuntimeError("Only one WideBandEvidence context may be installed at a time")
        WideBandEvidence._owner = self
        try:
            head_module = sys.modules[type(self.heads[0]).__module__]
            original_encode = head_module.encode_distribution_candidates
            original_forward = self.model.forward
            encoders = tuple(head.strip_encoder for head in self.heads)

            def forward(*args, **kwargs):
                self.stats["forwards"] += 1
                return original_forward(*args, **kwargs)

            def encode(projected, grid, point_valid, batch_indices, strip_encoder, edge_fusion,
                       hidden_dim, num_points, query_chunk_size):
                args = (projected, grid, point_valid, batch_indices, strip_encoder, edge_fusion,
                        hidden_dim, num_points, query_chunk_size)
                if strip_encoder not in encoders:
                    return original_encode(*args)
                return encode_wide_band(
                    *args, step_px=self.step_px, image_size=self.image_size,
                    fallback_encode=original_encode, buckets=self.buckets, stats=self.stats,
                    wide_chunk_size=self.wide_chunk_size,
                )

            self._replace(self.model, "forward", forward)
            self._replace(head_module, "encode_distribution_candidates", encode)
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        while self._restores:
            owner, name, existed, previous = self._restores.pop()
            if existed:
                setattr(owner, name, previous)
            else:
                delattr(owner, name)
        if WideBandEvidence._owner is self:
            WideBandEvidence._owner = None
        return False
