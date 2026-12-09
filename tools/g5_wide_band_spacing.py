"""Inference probe that restores the G5 DW tap spacing on the 2 px band.

Enter WideBandSpacingEvidence before G5CacheDiagnostic. The wider tap
spacing is interpolated on the band grid. Candidate endpoint padding still
follows the wide-band encoder.
"""

import sys

import torch
from torch import nn
import torch.nn.functional as F

from . import g5_wide_band


NORMAL_SPACING_PX = 8 / 3


class WideBandSpacingEvidence(g5_wide_band.WideBandEvidence):
    """Map DW side taps to 8/3 px without changing sampling or PW readout."""

    def __init__(self, model, *, image_size=(640, 640), collect_stats=True):
        super().__init__(model, 2, image_size=image_size, collect_stats=collect_stats,
                         wide_chunk_size=128)
        self._depthwise = {}
        for head in self.heads:
            depthwise = head.strip_encoder[0]
            if (not isinstance(depthwise, nn.Conv2d)
                    or depthwise.kernel_size != (3, 3)
                    or depthwise.padding != (1, 1)
                    or depthwise.dilation != (1, 1)
                    or depthwise.stride != (1, 1)
                    or depthwise.padding_mode != "zeros"
                    or depthwise.groups != depthwise.in_channels
                    or head.normal_points != 7 or head.offset_pixels != 8):
                raise ValueError("Expected the G5 3x3 depthwise convolution and 7 columns over ±8 px")
            self._depthwise[head.strip_encoder] = depthwise

    def __enter__(self):
        super().__enter__()
        try:
            encode_chunk = g5_wide_band._encode_chunk

            def encode_with_spacing(image, geometry, width, strip_encoder, edge_fusion,
                                    hidden_dim, vertical, outward):
                args = (image, geometry, width, strip_encoder, edge_fusion,
                        hidden_dim, vertical, outward)
                depthwise = self._depthwise.get(strip_encoder)
                if depthwise is None:
                    return encode_chunk(*args)

                _, span, lengths, *_ = geometry
                image_height, image_width = self.image_size
                pixels_per_unit = torch.where(vertical, image_width / 2, image_height / 2)
                intervals = lengths - 1
                step = span * pixels_per_unit / intervals.clamp_min(1)
                supported = (intervals >= 2) & (step >= NORMAL_SPACING_PX / 2)
                supported = supported.reshape(-1, 1, 1, 1)
                alpha = (NORMAL_SPACING_PX / step.clamp_min(NORMAL_SPACING_PX / 2) - 1)
                alpha = alpha.reshape(-1, 1, 1, 1)

                original = depthwise.forward
                instance_forward = vars(depthwise).get("forward")

                def spaced_forward(sampled):
                    adjacent = original(sampled)
                    distant = F.conv2d(sampled, depthwise.weight, depthwise.bias,
                                       padding=(1, 2), dilation=(1, 2), groups=depthwise.groups)
                    mixed = torch.lerp(adjacent, distant, alpha.to(adjacent.dtype))
                    return torch.where(supported, mixed, adjacent)

                # Preserve the outer strip_encoder call for cache instrumentation.
                # Restore DW before encode_wide_band can enter the original fallback.
                depthwise.forward = spaced_forward
                try:
                    return encode_chunk(*args)
                finally:
                    if instance_forward is None:
                        del depthwise.forward
                    else:
                        depthwise.forward = instance_forward

            self._replace(g5_wide_band, "_encode_chunk", encode_with_spacing)
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self
