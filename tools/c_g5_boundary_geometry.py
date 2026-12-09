"""Summarize the geometry of captured C and G5 sample grids on the CPU."""

import torch


_EDGES = ("L", "T", "R", "B")
_BAND_STEPS = (1, 2, 4, 8)
_GROUPS = ("all", "predicted_small", "predicted_other")
_EDGE_METRICS = ("normal_span_px", "candidate_spacing_px", "candidate_band_overlap_factor")
_BAND_METRICS = ("points_per_query", "ratio_to_g5_valid_points")
_METRIC_PATHS = (
    ("c_extent_coverage",),
    ("g5_valid_points_per_query",),
    *(("g5_edges", edge, metric) for edge in _EDGES for metric in _EDGE_METRICS),
    *(("wide_band", str(step), metric) for step in _BAND_STEPS for metric in _BAND_METRICS),
)
_DEFINITIONS = {
    "predicted_small": "First-layer G5 predicted box area < 32^2 input pixels, using no ground truth.",
    "c_extent_coverage": (
        "Per-query fraction of valid G5 points inside the matching edge's axis-aligned C sample extent. "
        "This measures spatial extent coverage only. Exact reconstruction is untested."
    ),
    "normal_span_px": "Per-query and edge range from the minimum to maximum valid G5 normal coordinate.",
    "candidate_spacing_px": (
        "Distance between adjacent centers sorted along each edge's normal axis within one query. "
        "Centers use valid samples at normal index 3."
    ),
    "candidate_band_overlap_factor": (
        "Per-query and edge ratio of total to union length for center intervals of +/-8 input pixels, "
        "clipped to the image bounds. Only centers with a valid sample at normal index 3 contribute."
    ),
    "wide_band": (
        "Per-query sum across valid edges of 5 along-edge points times (ceil(normal span / step) + 1). "
        "Counts estimate a quantized grid spanning the valid samples. Exact point reuse is untested."
    ),
}


def _describe(values):
    if not values.numel():
        return {"count": 0, "mean": None, "median": None, "p90": None, "p95": None}
    values = values.double()
    median, p90, p95 = torch.quantile(values, values.new_tensor([0.5, 0.9, 0.95])).tolist()
    return {
        "count": values.numel(),
        "mean": values.mean().item(),
        "median": median,
        "p90": p90,
        "p95": p95,
    }


def _candidate_metrics(normal, valid, axis_pixels):
    center_mask = valid[..., 3]
    center_count = center_mask.sum(dim=-1)
    center_sum = normal[..., 3].masked_fill(~center_mask, 0).sum(dim=-1)
    centers = center_sum / center_count.clamp_min(1) * axis_pixels
    centers = centers.masked_fill(center_count == 0, torch.inf).sort(dim=1).values
    has_center = torch.isfinite(centers)
    centers = centers.masked_fill(~has_center, 0)

    spacing = centers.diff(dim=1).masked_fill(~has_center[:, 1:], torch.nan)
    lower = (centers - 8).clamp_min(0)
    upper = (centers + 8).clamp_max(axis_pixels)
    total_width = (upper - lower).masked_fill(~has_center, 0).sum(dim=1)
    pair_overlap = (upper[:, :-1] - lower[:, 1:]).clamp_min(0)
    # Sorted centers give sorted interval endpoints even after clipping.
    union_width = total_width - pair_overlap.masked_fill(~has_center[:, 1:], 0).sum(dim=1)
    return spacing, total_width / union_width


def _geometry_observations(c_grid, c_valid, g5_grid, g5_valid, image_size):
    height, width = image_size
    valid_points = g5_valid.sum(dim=(1, 2, 3, 4))
    covered_points = torch.zeros_like(valid_points)
    steps = g5_grid.new_tensor(_BAND_STEPS)
    compact_points = g5_grid.new_zeros((g5_grid.shape[0], len(_BAND_STEPS)))
    observations = {("g5_valid_points_per_query",): valid_points}
    c_epsilon = torch.finfo(c_grid.dtype).eps
    g5_epsilon = torch.finfo(g5_grid.dtype).eps
    extent_epsilon = max(c_epsilon, g5_epsilon)

    for edge_index, edge in enumerate(_EDGES):
        c_points = c_grid[:, edge_index].flatten(1, 2)
        c_mask = c_valid[:, edge_index].flatten(1, 2).unsqueeze(-1)
        c_lower = c_points.masked_fill(~c_mask, torch.inf).amin(dim=1) - extent_epsilon
        c_upper = c_points.masked_fill(~c_mask, -torch.inf).amax(dim=1) + extent_epsilon
        g5_points = g5_grid[:, edge_index]
        g5_mask = g5_valid[:, edge_index]
        inside = (g5_points >= c_lower[:, None, None, None, :]).all(dim=-1)
        inside &= (g5_points <= c_upper[:, None, None, None, :]).all(dim=-1)
        covered_points += (inside & g5_mask).sum(dim=(1, 2, 3))

        normal_axis = edge_index % 2
        axis_pixels = (width, height)[normal_axis]
        normal = g5_points[..., normal_axis]
        has_points = g5_mask.flatten(1).any(dim=1)
        g5_lower = normal.masked_fill(~g5_mask, torch.inf).amin(dim=(1, 2, 3))
        g5_upper = normal.masked_fill(~g5_mask, -torch.inf).amax(dim=(1, 2, 3))
        span = ((g5_upper - g5_lower) * axis_pixels).masked_fill(~has_points, torch.nan)
        spacing, overlap = _candidate_metrics(normal, g5_mask, axis_pixels)
        observations[("g5_edges", edge, "normal_span_px")] = span
        observations[("g5_edges", edge, "candidate_spacing_px")] = spacing
        observations[("g5_edges", edge, "candidate_band_overlap_factor")] = overlap

        # Avoid rounding an integral span up because its normalized endpoints were rounded.
        span_for_count = (span - g5_epsilon * axis_pixels).clamp_min(0)
        edge_points = 5 * (torch.ceil(span_for_count[:, None] / steps) + 1)
        compact_points += edge_points.masked_fill(~has_points[:, None], 0)

    observations[("c_extent_coverage",)] = covered_points.double() / valid_points
    for index, step in enumerate(_BAND_STEPS):
        points = compact_points[:, index]
        observations[("wide_band", str(step), "points_per_query")] = points
        observations[("wide_band", str(step), "ratio_to_g5_valid_points")] = points.double() / valid_points
    return observations


class GeometryAccumulator:
    """Aggregate scalar observations across images and report pooled percentiles."""

    def __init__(self, image_size=(640, 640)):
        self.image_size = tuple(image_size)
        self._counts = dict.fromkeys(_GROUPS, 0)
        self._samples = {group: {path: [] for path in _METRIC_PATHS} for group in _GROUPS}

    def _report(self, groups):
        return {
            "queries": groups["all"]["queries"],
            "image_size": list(self.image_size),
            "definitions": dict(_DEFINITIONS),
            "groups": groups,
        }

    @staticmethod
    def _describe_group(query_count, samples):
        group = {"queries": query_count}
        for path, values in samples.items():
            metrics = group
            for name in path[:-1]:
                metrics = metrics.setdefault(name, {})
            metrics[path[-1]] = _describe(values)
        return group

    @torch.no_grad()
    def update(self, c_grid, c_valid, g5_grid, g5_valid, g5_boxes):
        """Collect one image's observations and return its standalone report."""
        observations = _geometry_observations(c_grid, c_valid, g5_grid, g5_valid, self.image_size)
        height, width = self.image_size
        box_pixels = g5_boxes[:, 2:] * g5_boxes.new_tensor([width, height])
        predicted_small = box_pixels.prod(dim=-1) < 32 ** 2
        group_masks = (torch.ones_like(predicted_small), predicted_small, ~predicted_small)
        groups = {}
        for name, mask in zip(_GROUPS, group_masks):
            count = int(mask.sum())
            self._counts[name] += count
            samples = {}
            for path, values in observations.items():
                selected = values[mask]
                selected = selected[torch.isfinite(selected)]
                self._samples[name][path].append(selected)
                samples[path] = selected
            groups[name] = self._describe_group(count, samples)
        return self._report(groups)

    def summarize(self):
        """Return the pooled report without retaining any captured grids."""
        groups = {}
        for name, stored in self._samples.items():
            samples = {path: torch.cat(chunks) if chunks else torch.empty(0) for path, chunks in stored.items()}
            groups[name] = self._describe_group(self._counts[name], samples)
        return self._report(groups)


def analyze_geometry(c_grid, c_valid, g5_grid, g5_valid, g5_boxes, image_size=(640, 640)):
    """Analyze CPU tensors in normalized image xy coordinates and L/T/R/B order.

    C grids have shape [Q, 4, 3, 3, 2] and G5 grids [Q, 4, 33, 5, 7, 2].
    Boolean validity masks match the grids without their xy dimensions. G5 boxes
    are normalized cxcywh and image_size gives (height, width) in input pixels.
    """
    return GeometryAccumulator(image_size).update(c_grid, c_valid, g5_grid, g5_valid, g5_boxes)
