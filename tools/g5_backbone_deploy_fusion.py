"""Reversible FP32 Conv/BN fusion for HGNetv2 backbone ConvBNAct modules.

Only the convolution and normalization are replaced. Explicit ZeroPad2d,
activation, LAB, encoder and G5 modules retain their original objects. This
deployment transformation can change floating-point rounding, not the formula.
"""

from copy import deepcopy

import torch
from torch import nn


class G5BackboneDeployFusion:
    def __init__(self, model):
        self.model = model
        self._active = False
        self._replacements = []
        self._converted = []

    def report(self):
        return dict(converted_count=len(self._converted), modules=deepcopy(self._converted))

    def _replace(self, owner, name, replacement):
        self._replacements.append((owner, name, getattr(owner, name)))
        setattr(owner, name, replacement)

    def _convert(self, block, path, frozen_bn_type):
        norm = block.bn
        if type(norm) is nn.Identity:
            return
        if type(norm) not in (nn.BatchNorm2d, frozen_bn_type):
            raise ValueError(f'Unsupported HGNetv2 normalization at {path}')
        if norm.running_mean is None or norm.running_var is None:
            raise ValueError(f'Backbone fusion requires running BN statistics at {path}')

        conv_owner, conv_name, zero_pad = block, 'conv', False
        if type(block.conv) is nn.Sequential:
            if (len(block.conv) != 2 or type(block.conv[0]) is not nn.ZeroPad2d
                    or type(block.conv[1]) is not nn.Conv2d):
                raise ValueError(f'Unsupported padded HGNetv2 convolution at {path}')
            conv_owner, conv_name, zero_pad = block.conv, '1', True
        conv = getattr(conv_owner, conv_name)
        if type(conv) is not nn.Conv2d or conv.out_channels != norm.num_features:
            raise ValueError(f'Expected a matching Conv2d/BN pair at {path}')

        weight = norm.weight if norm.weight is not None else torch.ones_like(norm.running_mean)
        offset = norm.bias if norm.bias is not None else torch.zeros_like(norm.running_mean)
        bias = conv.bias if conv.bias is not None else torch.zeros_like(norm.running_mean)
        scale = weight * (norm.running_var + norm.eps).rsqrt()
        converted = deepcopy(conv)
        converted.weight = nn.Parameter(conv.weight * scale.reshape(-1, 1, 1, 1), requires_grad=False)
        converted.bias = nn.Parameter((bias - norm.running_mean) * scale + offset, requires_grad=False)
        converted.eval().requires_grad_(False)
        self._replace(conv_owner, conv_name, converted)
        self._replace(block, 'bn', nn.Identity().eval())
        self._converted.append(dict(name=path, kind=type(block).__name__,
                                    norm=type(norm).__name__, groups=conv.groups, zero_pad=zero_pad))

    def __enter__(self):
        if self._active:
            raise RuntimeError('Backbone deployment fusion context is already active')
        if any(module.training for module in self.model.modules()):
            raise ValueError('Backbone deployment fusion requires an eval model')
        if any(parameter.requires_grad for parameter in self.model.parameters()):
            raise ValueError('Backbone deployment fusion requires frozen model parameters')
        if 'backbone' not in self.model._modules or self.model.backbone is None:
            raise ValueError('Expected model.backbone as a registered module')
        backbone = self.model.backbone
        tensors = tuple(backbone.parameters()) + tuple(backbone.buffers())
        if any(value.is_floating_point() and value.dtype != torch.float32 for value in tensors):
            raise ValueError('Backbone deployment fusion currently requires FP32 tensors')

        # Delay repository imports until the runner has selected its frozen src.
        from src.nn.backbone.common import FrozenBatchNorm2d
        from src.nn.backbone.hgnetv2 import ConvBNAct

        self._active = True
        self._converted = []
        try:
            # Temporary weights must have normal version counters even when
            # conversion is requested inside an outer inference_mode context.
            with torch.inference_mode(False), torch.no_grad():
                for name, module in list(backbone.named_modules()):
                    if type(module) is ConvBNAct:
                        self._convert(module, 'backbone' + ('.' + name if name else ''), FrozenBatchNorm2d)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        while self._replacements:
            owner, name, original = self._replacements.pop()
            setattr(owner, name, original)
        self._active = False
        return False
