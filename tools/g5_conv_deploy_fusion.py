"""Reversible encoder-only Conv/BN and VGG branch deployment fusion.

Use on a frozen eval model and run its forward under inference_mode/no_grad.
Only the repository's two supported encoder module types are converted. The
decoder, G5 heads, checkpoint tensors and their original module objects remain
unchanged. Floating-point rounding can differ from the unfused evaluation.
"""

from copy import deepcopy

import torch

from src.zoo.dfine.hybrid_encoder import ConvNormLayer_fuse, VGGBlock


class G5ConvDeployFusion:
    def __init__(self, model):
        self.model = model
        self._active = False
        self._replacements = []
        self._converted = []

    def _convert(self, owner, name, path):
        module = owner._modules[name]
        if type(module) not in (ConvNormLayer_fuse, VGGBlock):
            for child_name in tuple(module._modules):
                if module._modules[child_name] is not None:
                    self._convert(module, child_name, path + '.' + child_name)
            return

        deployed_attribute = 'conv_bn_fused' if type(module) is ConvNormLayer_fuse else 'conv'
        if hasattr(module, deployed_attribute):
            return
        branches = [module] if type(module) is ConvNormLayer_fuse else [module.conv1, module.conv2]
        if any(branch.conv.bias is not None for branch in branches):
            # Existing convert_to_deploy formulas assume bias-free convolutions.
            raise ValueError(f'Unsupported convolution bias in {path}')

        reference = next(module.parameters())
        converted = deepcopy(module)
        converted.convert_to_deploy()
        converted.to(device=reference.device, dtype=reference.dtype).eval().requires_grad_(False)
        self._replacements.append((owner, name, module))
        owner._modules[name] = converted
        self._converted.append(dict(name=path, kind=type(module).__name__))

    def __enter__(self):
        if self._active:
            raise RuntimeError('Encoder deployment fusion context is already active')
        if any(module.training for module in self.model.modules()):
            raise ValueError('Encoder deployment fusion requires an eval model')
        if any(parameter.requires_grad for parameter in self.model.parameters()):
            raise ValueError('Encoder deployment fusion requires frozen model parameters')
        if 'encoder' not in self.model._modules:
            raise ValueError('Expected model.encoder as a registered module')
        self._active = True
        self._converted = []
        try:
            # Conversion should also create ordinary versioned tensors when the
            # caller entered inference_mode before this context.
            with torch.inference_mode(False), torch.no_grad():
                self._convert(self.model, 'encoder', 'encoder')
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for owner, name, original in reversed(self._replacements):
            owner._modules[name] = original
        self._replacements.clear()
        self._active = False
        return False

    def report(self):
        return dict(converted_count=len(self._converted), modules=deepcopy(self._converted))
