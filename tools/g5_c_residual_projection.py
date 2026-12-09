"""Eval-only G5 projection reconstruction from C32 and 16 residual directions."""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


INPUT_CHANNELS, C_CHANNELS, G5_CHANNELS, EXTRA_CHANNELS = 256, 32, 64, 16


def residual_projection_parameters(c_projection, g5_projection, affine, basis, residual_mean):
    for conv, expected in ((c_projection, C_CHANNELS), (g5_projection, G5_CHANNELS)):
        if (not isinstance(conv, nn.Conv2d) or conv.weight.shape != (expected, INPUT_CHANNELS, 1, 1)
                or conv.bias is None or conv.stride != (1, 1) or conv.padding != (0, 0)
                or conv.dilation != (1, 1) or conv.groups != 1 or conv.weight.dtype != torch.float32):
            raise ValueError('Expected the retained FP32 1x1 C32 and G5 64-channel projections')
    device = g5_projection.weight.device
    if any(tensor.device != device for tensor in (c_projection.weight, c_projection.bias, g5_projection.bias)):
        raise ValueError('Expected both original projections on the same device')

    def fp64(value):
        return torch.as_tensor(value, dtype=torch.float64, device='cpu').detach()

    c_weight, g5_weight = (fp64(conv.weight).flatten(1) for conv in (c_projection, g5_projection))
    c_bias, g5_bias = (fp64(conv.bias) for conv in (c_projection, g5_projection))
    ridge_weight, ridge_bias = fp64(affine['weight']), fp64(affine['bias'])
    basis, residual_mean = fp64(basis), fp64(residual_mean)
    if (ridge_weight.shape != (G5_CHANNELS, C_CHANNELS) or ridge_bias.shape != (G5_CHANNELS,)
            or basis.shape != (G5_CHANNELS, EXTRA_CHANNELS) or residual_mean.shape != (G5_CHANNELS,)
            or not all(bool(torch.isfinite(value).all())
                       for value in (ridge_weight, ridge_bias, basis, residual_mean))):
        raise ValueError('Expected a finite C32 ridge affine and fixed 16-direction residual basis')
    identity = torch.eye(EXTRA_CHANNELS, dtype=torch.float64)
    if not torch.allclose(basis.T @ basis, identity, atol=1e-6, rtol=1e-6):
        raise ValueError('Expected an orthonormal residual basis')

    # If G is the original G5 map and E = G - (A C + b), use P = Uᵀ(E - m).
    # Fold P into a 256-to-16 projection, then recover G as A C + U P + b + m.
    extra_weight = basis.T @ (g5_weight - ridge_weight @ c_weight)
    extra_bias = basis.T @ (g5_bias - ridge_weight @ c_bias - ridge_bias - residual_mean)
    reconstruct_weight = torch.cat((ridge_weight, basis), dim=1)
    return tuple(value.to(device=device, dtype=torch.float32) for value in
        (extra_weight[:, :, None, None], extra_bias, reconstruct_weight[:, :, None, None], ridge_bias + residual_mean))


@contextmanager
def reuse_c_residual_projection(model, affine, basis, residual_mean):
    """Use one same-forward C map and project 16 more channels from the original G5 input."""
    if model.feature_level != 0 or model.training:
        raise ValueError('Expected an eval detector with C and G5 on the same encoder feature level')
    c_projection = model.frontend.projection
    g5_projection = model.refiner.heads[0].projection
    extra_weight, extra_bias, weight, bias = residual_projection_parameters(
        c_projection, g5_projection, affine, basis, residual_mean)
    device = weight.device
    stats = dict(forwards=0, c_projections=0, supplemental_projections=0, g5_reconstructions=0)
    active, cached, used = False, None, False

    def start(_module, _inputs):
        nonlocal active, cached, used
        autocast_enabled = (torch.is_autocast_cpu_enabled() if device.type == 'cpu'
                            else torch.is_autocast_enabled())
        if model.training or torch.is_grad_enabled() or autocast_enabled:
            raise RuntimeError('C residual projection requires FP32 eval and disabled gradients')
        if active:
            raise RuntimeError('C residual projection requires one active detector forward')
        active, cached, used = True, None, False
        stats['forwards'] += 1

    def capture(_module, _inputs, output):
        nonlocal cached
        if not active or cached is not None or used:
            raise RuntimeError('Expected one C projection in the same detector forward')
        cached = output
        stats['c_projections'] += 1

    def reconstruct(source):
        nonlocal cached, used
        if not active or cached is None or used:
            raise RuntimeError('Expected one unconsumed C map in the same detector forward')
        c_map, cached, used = cached, None, True
        if (source.ndim != 4 or source.shape[1] != INPUT_CHANNELS
                or c_map.shape != (source.shape[0], C_CHANNELS, *source.shape[2:])
                or source.device != device or c_map.device != device
                or source.dtype != torch.float32 or c_map.dtype != torch.float32):
            raise RuntimeError('Expected aligned FP32 C and G5 feature maps')
        extra_map = F.conv2d(source, extra_weight, extra_bias)
        stats['supplemental_projections'] += 1
        rebuilt = F.conv2d(torch.cat((c_map, extra_map), dim=1), weight, bias)
        stats['g5_reconstructions'] += 1
        return rebuilt

    def end(_module, _inputs, output):
        nonlocal active, cached, used
        missing = active and not used and output is not None
        active, cached, used = False, None, False
        if missing:
            raise RuntimeError('Expected one completed C-to-G5 reconstruction per detector forward')

    sentinel = object()
    previous = vars(g5_projection).get('forward', sentinel)
    with (model.register_forward_pre_hook(start),
          c_projection.register_forward_hook(capture),
          model.register_forward_hook(end, always_call=True)):
        g5_projection.forward = reconstruct
        try:
            yield stats
        finally:
            if previous is sentinel:
                del g5_projection.forward
            else:
                g5_projection.forward = previous
