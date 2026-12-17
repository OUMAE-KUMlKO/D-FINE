"""Compact reductions for the existing axis-aligned G5 wide-band grid.

Install after the target model's wide/shared inference contexts. This does not
remove or change the candidate grid, buckets, sample positions or encoding.
The real candidate-grid producer masks both coordinates of invalid points to
-1 and keeps valid coordinates in [-1, 1]. Its normal coordinate repeats over
tangent rows, and its tangent coordinate repeats over candidates/columns.
Under that contract, max over the original coordinate grid selects the same
valid coordinate before axis selection, avoiding full-size temporary tensors.

Only the exact cached grid inside the first shared-evidence encoding call is
eligible. Other calls, training, gradients and non-FP32 take the original
function. Like the other experimental contexts, use with one model at a time,
without concurrent calls or compilation. No GPU values are copied to the CPU.
"""

from copy import deepcopy

import torch

from tools import g5_wide_band as wide
from tools.g5_cache_diagnostic import G5CacheDiagnostic


def _compact_band_geometry(grid, point_valid, image_size, step_px, vertical, outward):
    normal_xy = grid.amax(dim=3)
    target_valid = point_valid.any(dim=3)
    normal = torch.where(vertical[None, :, None, None],
                         normal_xy[..., 0], normal_xy[..., 1])
    normal = normal * outward[None, :, None, None]
    targets = normal.masked_fill(~target_valid, torch.inf)

    tangent_xy = grid.amax(dim=(2, 4))
    tangent = torch.where(vertical[None, :, None],
                          tangent_xy[..., 1], tangent_xy[..., 0])
    # Invalid grid coordinates are finite (-1), so isfinite(tangent) would
    # incorrectly mark all-invalid rows usable after this compact reduction.
    tangent_valid = point_valid.any(dim=4).any(dim=2)
    tangent = tangent.masked_fill(~tangent_valid, 0)

    # Keep all arithmetic after coordinate recovery in its original order.
    band_start = targets.amin(dim=(2, 3))
    edge_valid = band_start.isfinite()
    band_start = band_start.masked_fill(~edge_valid, 0)
    band_end = targets.masked_fill(~target_valid, -torch.inf).amax(dim=(2, 3))
    band_end = band_end.masked_fill(~edge_valid, 0)
    span = band_end - band_start
    height, width = image_size
    pixels_per_unit = torch.where(vertical, width / 2, height / 2)
    lengths = (span * pixels_per_unit / step_px).ceil().long() + 1
    targets = torch.where(target_valid, targets, band_start[..., None, None])
    target_fraction = (targets - band_start[..., None, None]) / torch.where(
        span > 0, span, torch.ones_like(span)
    )[..., None, None]
    return (band_start, span, lengths, tangent, tangent_valid, target_fraction, target_valid)


class G5CompactBandGeometry:
    """Temporarily replace only tools.g5_wide_band._band_geometry."""

    _owner = None

    def __init__(self, model):
        self.model = model
        self.heads = tuple(model.refiner.heads)
        self.stats = dict(calls=0, compact_calls=0, bypasses=0)
        self._original = None

    def report(self):
        return deepcopy(self.stats)

    def __enter__(self):
        if G5CompactBandGeometry._owner is not None:
            raise RuntimeError('Only one G5CompactBandGeometry context may be installed at a time')
        evidence, shared = wide.WideBandEvidence._owner, G5CacheDiagnostic._owner
        if (evidence is None or evidence.model is not self.model
                or shared is None or shared.model is not self.model
                or shared.mode != 'shared_evidence'):
            raise RuntimeError('G5CompactBandGeometry requires target wide and shared contexts')
        self._original = wide._band_geometry
        original = self._original

        def geometry(grid, point_valid, image_size, step_px, vertical, outward):
            self.stats['calls'] += 1
            cached = shared._grid
            eligible = (
                wide.WideBandEvidence._owner is evidence
                and G5CacheDiagnostic._owner is shared
                and shared._forward_active and shared._encoding_layer.get() == 0
                and cached is not None and grid is cached[0] and point_valid is cached[1]
                and not self.model.training and not torch.is_grad_enabled()
                and all(not head.training and head.projection.weight.dtype == torch.float32
                        for head in self.heads)
                and grid.dtype == torch.float32 and point_valid.dtype == torch.bool
            )
            args = (grid, point_valid, image_size, step_px, vertical, outward)
            if eligible:
                self.stats['compact_calls'] += 1
                return _compact_band_geometry(*args)
            self.stats['bypasses'] += 1
            return original(*args)

        G5CompactBandGeometry._owner = self
        wide._band_geometry = geometry
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self._original is not None:
            wide._band_geometry = self._original
            self._original = None
        if G5CompactBandGeometry._owner is self:
            G5CompactBandGeometry._owner = None
        return False
