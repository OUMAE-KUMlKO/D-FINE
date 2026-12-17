"""Inference-only probe: pool wide-band tangent rows before the 64-channel PW.

Enter before the wide/shared inference contexts. The original DW and its ReLU
still see all five tangent rows; only PW and its ReLU move after masked pooling.
This is approximate because mean and the final ReLU do not commute. Oversized
candidate-patch fallback retains the original encoder, including both ReLUs.
"""

from copy import deepcopy
import sys

import torch
from torch import nn

from . import g5_wide_band


class G5EarlyTangentPool:
    _owner = None

    def __init__(self, model):
        self.model = model
        self._restores = []
        self._tangent_mask = None
        self._stats = dict(output_dim=64, wide_calls=0, fallback_calls=0, bypasses=0,
                           pointwise_positions_before=0, pointwise_positions_after=0)

    def report(self):
        return deepcopy(self._stats)

    def _replace(self, owner, name, value):
        self._restores.append((owner, name, name in vars(owner), vars(owner).get(name)))
        setattr(owner, name, value)

    def __enter__(self):
        if G5EarlyTangentPool._owner is not None:
            raise RuntimeError('Only one G5EarlyTangentPool context may be installed')
        if any(module.training for module in self.model.modules()):
            raise ValueError('Early tangent pooling requires an eval model')
        if any(parameter.requires_grad for parameter in self.model.parameters()):
            raise ValueError('Early tangent pooling requires frozen model parameters')
        heads = self.model.refiner.heads
        if len(heads) != 6:
            raise ValueError('Expected all six G5 heads')
        head, encoder = heads[0], heads[0].strip_encoder
        if not isinstance(encoder, nn.Sequential) or len(encoder) != 4:
            raise ValueError('Expected DW, ReLU, PW, ReLU strip encoder')
        dw, dw_relu, pw, pw_relu = encoder
        if (head.hidden_dim != 64 or head.num_points != 5 or head.normal_points != 7
                or not isinstance(dw, nn.Conv2d) or not isinstance(pw, nn.Conv2d)
                or not isinstance(dw_relu, nn.ReLU) or not isinstance(pw_relu, nn.ReLU)
                or (dw.in_channels, dw.out_channels, dw.groups) != (64, 64, 64)
                or dw.kernel_size != (3, 3) or dw.stride != (1, 1)
                or dw.padding != (1, 1) or dw.dilation != (1, 1)
                or (pw.in_channels, pw.out_channels, pw.groups) != (64, 64, 1)
                or pw.kernel_size != (1, 1) or pw.stride != (1, 1)
                or pw.padding != (0, 0) or pw.dilation != (1, 1)
                or head.edge_fusion[0].weight.shape != (64, 7 * 64)):
            raise ValueError('Expected the 64-channel G5 encoder with five tangent and seven normal points')
        for module_name, class_name in (('tools.g5_wide_band', 'WideBandEvidence'),
                                        ('tools.g5_cache_diagnostic', 'G5CacheDiagnostic')):
            module = sys.modules.get(module_name)
            owner = getattr(getattr(module, class_name, None), '_owner', None)
            if owner is not None and owner.model is self.model:
                raise RuntimeError('Install early tangent pooling before wide/shared contexts')

        original_forward = encoder.forward
        original_chunk = g5_wide_band._encode_chunk

        def encoder_forward(sampled):
            if self.model.training or encoder.training or torch.is_grad_enabled():
                raise RuntimeError('Early tangent pooling requires eval execution under no_grad or inference_mode')
            mask = self._tangent_mask
            if mask is None:
                self._stats['fallback_calls'] += 1
                return original_forward(sampled)
            if mask.shape != (sampled.shape[0], 1, sampled.shape[2], 1):
                raise RuntimeError('Wide-band tangent mask and sampled patch shapes disagree')
            self._stats['wide_calls'] += 1
            self._stats['pointwise_positions_before'] += sampled.shape[0] * sampled.shape[2] * sampled.shape[3]
            self._stats['pointwise_positions_after'] += sampled.shape[0] * sampled.shape[3]
            spatial = dw_relu(dw(sampled))
            count = mask.sum(dim=2, keepdim=True)
            pooled = spatial.masked_fill(~mask, 0).sum(dim=2, keepdim=True) / count.clamp_min(1)
            encoded = pw_relu(pw(pooled))
            return encoded.masked_fill(count == 0, 0)

        def encode_chunk(image, geometry, width, strip_encoder, edge_fusion,
                         hidden_dim, vertical, outward):
            args = (image, geometry, width, strip_encoder, edge_fusion, hidden_dim, vertical, outward)
            if strip_encoder is not encoder:
                self._stats['bypasses'] += 1
                return original_chunk(*args)
            previous = self._tangent_mask
            tangent_valid = geometry[4]
            self._tangent_mask = tangent_valid.reshape(-1, 1, tangent_valid.shape[-1], 1)
            try:
                return original_chunk(*args)
            finally:
                self._tangent_mask = previous

        G5EarlyTangentPool._owner = self
        try:
            # Keep the same module object so subsequently installed cache
            # instrumentation can wrap forward and still count encoder calls.
            self._replace(encoder, 'forward', encoder_forward)
            self._replace(g5_wide_band, '_encode_chunk', encode_chunk)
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
        self._tangent_mask = None
        if G5EarlyTangentPool._owner is self:
            G5EarlyTangentPool._owner = None
        return False
