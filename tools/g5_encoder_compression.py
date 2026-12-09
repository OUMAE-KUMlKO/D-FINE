"""Structured channel pruning of the first shared G5 evidence encoder.

Enter before wide/shared/cache inference contexts. Only internal encoder
channels change: the candidate evidence output remains 64 dimensional.
Channel selection uses the original weights, never validation data. The
zero-adaptation experiment is approximate; width 64 is the identity control.
"""
from copy import deepcopy
import sys

import torch
from torch import nn


_COMPONENTS = ('projection', 'strip_encoder', 'edge_fusion')


def _channel_indices(head, width):
    if width == 64:
        return torch.arange(64), torch.arange(64)
    # CPU float64 makes the one-time ranking independent of GPU reduction
    # arithmetic; this preparation is outside the inference timing interval.
    projection = head.projection.weight.detach().cpu().double()
    depthwise = head.strip_encoder[0].weight.detach().cpu().double()
    pointwise = head.strip_encoder[2].weight.detach().cpu().double()
    edge = head.edge_fusion[0].weight.detach().cpu().double()
    input_score = (projection.flatten(1).norm(dim=1)
                   * depthwise.flatten(1).norm(dim=1)
                   * pointwise.square().sum(dim=(0, 2, 3)).sqrt())
    output_score = (pointwise.flatten(1).norm(dim=1)
                    * edge.reshape(64, head.normal_points, 64).square().sum(dim=(0, 1)).sqrt())
    if not bool(torch.isfinite(input_score).all() and torch.isfinite(output_score).all()):
        raise ValueError('Channel importance requires finite encoder weights')
    # Stable tie handling followed by original channel order preserves the
    # normal-position-major layout expected by edge_fusion.
    return tuple(torch.argsort(score, descending=True, stable=True)[:width].sort().values
                 for score in (input_score, output_score))


def _pruned_copies(head, ins, outs, width):
    modules = {name: deepcopy(getattr(head, name)) for name in _COMPONENTS}
    if width == 64:
        return modules
    projection = modules['projection']
    device = projection.weight.device
    ins, outs = ins.to(device), outs.to(device)
    projection.weight = nn.Parameter(projection.weight.index_select(0, ins).clone(), requires_grad=False)
    if projection.bias is not None:
        projection.bias = nn.Parameter(projection.bias.index_select(0, ins).clone(), requires_grad=False)
    projection.out_channels = width

    depthwise, pointwise = modules['strip_encoder'][0], modules['strip_encoder'][2]
    depthwise.weight = nn.Parameter(depthwise.weight.index_select(0, ins).clone(), requires_grad=False)
    if depthwise.bias is not None:
        depthwise.bias = nn.Parameter(depthwise.bias.index_select(0, ins).clone(), requires_grad=False)
    depthwise.in_channels = depthwise.out_channels = depthwise.groups = width
    pointwise.weight = nn.Parameter(
        pointwise.weight.index_select(0, outs).index_select(1, ins).clone(), requires_grad=False)
    if pointwise.bias is not None:
        pointwise.bias = nn.Parameter(pointwise.bias.index_select(0, outs).clone(), requires_grad=False)
    pointwise.in_channels = pointwise.out_channels = width

    linear = modules['edge_fusion'][0]
    columns = (torch.arange(head.normal_points, device=device)[:, None] * 64 + outs[None]).flatten()
    linear.weight = nn.Parameter(linear.weight.index_select(1, columns).clone(), requires_grad=False)
    linear.in_features = head.normal_points * width
    return modules


class G5EncoderCompression:
    _owner = None

    def __init__(self, model, channels=48):
        if type(channels) is not int or channels not in (32, 48, 64):
            raise ValueError('Compression width must be 32, 48 or identity 64')
        self.model, self.channels = model, channels
        self._originals = []
        self._report = dict(channels=channels, output_dim=64)

    def __enter__(self):
        if G5EncoderCompression._owner is not None:
            raise RuntimeError('Only one G5EncoderCompression context may be installed')
        if any(module.training for module in self.model.modules()):
            raise ValueError('Encoder compression requires an eval model')
        if any(parameter.requires_grad for parameter in self.model.parameters()):
            raise ValueError('Encoder compression requires frozen model parameters')
        heads = self.model.refiner.heads
        if len(heads) != 6:
            raise ValueError('Expected all six G5 heads')
        head = heads[0]
        if (head.hidden_dim != 64 or head.projection.out_channels != 64
                or head.strip_encoder[0].groups != 64
                or head.strip_encoder[2].weight.shape[:2] != (64, 64)
                or head.edge_fusion[0].weight.shape != (64, head.normal_points * 64)):
            raise ValueError('Expected the original 64-channel G5 encoder')
        parameters = tuple(p for name in _COMPONENTS for p in getattr(head, name).parameters())
        if any(parameter.dtype != torch.float32 for parameter in parameters):
            raise ValueError('Encoder compression currently requires FP32 weights')
        for module_name, class_name in (('tools.g5_wide_band', 'WideBandEvidence'),
                                        ('tools.g5_cache_diagnostic', 'G5CacheDiagnostic')):
            module = sys.modules.get(module_name)
            owner = getattr(getattr(module, class_name, None), '_owner', None)
            if owner is not None and owner.model is self.model:
                raise RuntimeError('Install encoder compression before wide/shared contexts')
        G5EncoderCompression._owner = self
        try:
            with torch.inference_mode(False), torch.no_grad():
                ins, outs = _channel_indices(head, self.channels)
                copies = _pruned_copies(head, ins, outs, self.channels)
                before = sum(parameter.numel() for parameter in parameters)
                after = sum(parameter.numel() for module in copies.values() for parameter in module.parameters())
                self._report = dict(channels=self.channels, output_dim=64,
                    selected_input=ins.tolist(), selected_output=outs.tolist(),
                    encoder_parameter_count_before=before, encoder_parameter_count_after=after,
                    encoder_parameter_reduction=before-after,
                    encoder_parameter_reduction_pct=100 * (before-after) / before,
                    selection='weight_only_cpu_float64_path_norms_stable_topk')
                for name, module in copies.items():
                    self._originals.append((head, name, getattr(head, name)))
                    setattr(head, name, module.eval().requires_grad_(False))
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        while self._originals:
            head, name, original = self._originals.pop()
            setattr(head, name, original)
        if G5EncoderCompression._owner is self:
            G5EncoderCompression._owner = None
        return False

    def report(self):
        return deepcopy(self._report)
