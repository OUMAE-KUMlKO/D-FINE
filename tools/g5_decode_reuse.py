"""Temporarily reuse G5 boxes for the decoder's immediately following decode.

Install after the wide-band/shared-evidence/support/scalar-cache contexts.
Only ordinary FP32 eval/no-grad calls without autocast or a deployed project
are eligible. Training, gradients and denoising retain their original path.
The pre-G5 coarse decode and G5 validity decode always remain in place.

This context targets the existing TransformerDecoder's nested
``distance2bbox(refs, integral(corners, project), scale)`` call site. It uses a
private deferred value, never a box tensor masquerading as distances. A
mismatched consumer materializes the original distances before decoding.
As with the other diagnostic contexts, use one model at a time, without
concurrent execution, torch.compile, or hooks that modify intermediate values.
"""

from copy import deepcopy
from dataclasses import dataclass
import sys

import torch


def _modules(model):
    decoder = sys.modules[type(model.decoder.decoder).__module__]
    heads = tuple(dict.fromkeys(sys.modules[type(head).__module__]
                               for head in model.refiner.heads))
    return decoder, heads


def restoration_stamp(model):
    """Capture just the method/function bindings replaced by this context."""
    decoder, heads = _modules(model)
    return (model.forward, model.refiner.forward, model.decoder.integral.forward,
            *(head.forward for head in model.refiner.heads), decoder.distance2bbox,
            *(module.distance2bbox for module in heads))


@dataclass
class _DeferredDecode:
    corners: torch.Tensor
    project: torch.Tensor
    refs: torch.Tensor
    scale: torch.Tensor
    boxes: torch.Tensor
    result: dict
    layer: int


class G5DecodeReuse:
    _owner = None

    def __init__(self, model):
        self.model = model
        self.heads = tuple(model.refiner.heads)
        self.stats = dict(forwards=0, layers=[dict(
            pre_decodes=0, head_decodes=0, post_decodes_skipped=0, bypasses=0)
            for _ in self.heads])
        self._restores = []
        self._forward_active = False
        self._clear()

    def report(self):
        return deepcopy(self.stats)

    def _clear(self):
        self._pending = self._active_refiner = None
        self._last_integral = self._last_decode = None

    def _replace(self, owner, name, value):
        existed, previous = name in vars(owner), vars(owner).get(name)
        setattr(owner, name, value)
        self._restores.append((owner, name, existed, previous))

    def _eligible(self, distribution, boxes):
        model, decoder = self.model, self.model.decoder
        up, scale = distribution['up'], distribution['reg_scale']
        if (model.training or model.refiner.training or decoder.training
                or decoder.decoder.training or any(head.training for head in self.heads)
                or torch.is_grad_enabled() or distribution['num_denoising']
                or torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled()
                or hasattr(decoder.decoder, 'project') or decoder.integral._forward_hooks
                or decoder.integral._forward_pre_hooks):
            return False
        tensors = (distribution['pred_corners'], distribution['ref_points'], boxes, up)
        if any(not isinstance(value, torch.Tensor) or value.dtype != torch.float32
               for value in tensors):
            return False
        if not isinstance(scale, torch.Tensor) or scale.numel() != 1:
            return False
        if scale.dtype != torch.float32:
            # Integer abs precedes FP32 conversion in the native decoder. The
            # minimum signed integer is the exceptional overflow case. Validate
            # once at installation; changed/unversioned integer scales bypass.
            if (scale is not self._integer_scale or scale.is_inference()
                    or scale._version != self._integer_scale_version):
                return False
        return True

    def _install(self):
        model, decoder = self.model, self.model.decoder
        decoder_module, head_modules = _modules(model)
        original_forward = model.forward
        original_refiner = model.refiner.forward
        original_integral = decoder.integral.forward
        original_decode = decoder_module.distance2bbox
        self._integer_scale = self._integer_scale_version = None
        scale = decoder.reg_scale
        if (scale.dtype in (torch.int32, torch.int64) and scale.numel() == 1
                and not scale.is_inference()
                and scale.detach().cpu().item() != torch.iinfo(scale.dtype).min):
            self._integer_scale, self._integer_scale_version = scale, scale._version

        def forward(*args, **kwargs):
            if self._forward_active:
                raise RuntimeError('G5 decode reuse does not support nested model forwards')
            self._clear()
            self._forward_active = True
            self.stats['forwards'] += 1
            try:
                return original_forward(*args, **kwargs)
            finally:
                self._forward_active = False
                self._clear()

        def refiner(layer_index, feature, queries, boxes, image_size, distribution,
                    *args, **kwargs):
            if not self._forward_active:
                return original_refiner(layer_index, feature, queries, boxes,
                                        image_size, distribution, *args, **kwargs)
            self._pending = None
            counts = self.stats['layers'][layer_index]
            last = self._last_decode
            matched = (last is not None and last[0] is distribution['pred_corners']
                       and last[2] is distribution['ref_points']
                       and last[3] is distribution['reg_scale'] and last[4] is boxes)
            counts['pre_decodes'] += int(matched)
            eligible = (matched and last[1].dtype == torch.float32
                        and self._eligible(distribution, boxes))
            active = dict(layer=layer_index, result=None)
            self._active_refiner = active
            try:
                output = original_refiner(layer_index, feature, queries, boxes,
                                          image_size, distribution, *args, **kwargs)
            finally:
                self._active_refiner = None
            corrected = output[0] if isinstance(output, tuple) else output
            result = active['result']
            if (eligible and result is not None and corrected.dtype == torch.float32
                    and result['pred_boxes'].shape == boxes.shape):
                self._pending = _DeferredDecode(corrected, last[1], last[2], last[3],
                                                boxes, result, layer_index)
            else:
                counts['bypasses'] += 1
            return output

        def integral(corners, project):
            pending, self._pending = self._pending, None
            if pending is not None:
                if corners is pending.corners and project is pending.project:
                    self._last_integral = None
                    return pending
                self.stats['layers'][pending.layer]['bypasses'] += 1
            result = original_integral(corners, project)
            if self._forward_active:
                self._last_integral = (corners, project, result)
            return result

        def decode(refs, distances, scale):
            if isinstance(distances, _DeferredDecode):
                row = self.stats['layers'][distances.layer]
                if refs is distances.refs and scale is distances.scale:
                    row['post_decodes_skipped'] += 1
                    # Invalid rows retained their original logits, so use the
                    # already decoded coarse boxes, including NaN fallbacks.
                    return torch.where(distances.result['refinement_mask'][..., None],
                                       distances.result['pred_boxes'], distances.boxes)
                row['bypasses'] += 1
                distances = original_integral(distances.corners, distances.project)
            result = original_decode(refs, distances, scale)
            last = self._last_integral
            if self._forward_active and last is not None and last[2] is distances:
                self._last_decode = (last[0], last[1], refs, scale, result)
            return result

        self._replace(model, 'forward', forward)
        self._replace(model.refiner, 'forward', refiner)
        self._replace(decoder.integral, 'forward', integral)
        self._replace(decoder_module, 'distance2bbox', decode)
        for module in head_modules:
            original = module.distance2bbox

            def head_decode(*args, original=original, **kwargs):
                if self._active_refiner is not None:
                    self.stats['layers'][self._active_refiner['layer']]['head_decodes'] += 1
                return original(*args, **kwargs)

            self._replace(module, 'distance2bbox', head_decode)
        for index, head in enumerate(self.heads):
            original = head.forward

            def head_forward(*args, original=original, index=index, **kwargs):
                result = original(*args, **kwargs)
                active = self._active_refiner
                if active is not None and active['layer'] == index:
                    active['result'] = result
                return result

            self._replace(head, 'forward', head_forward)

    def __enter__(self):
        if G5DecodeReuse._owner is not None:
            raise RuntimeError('Only one G5DecodeReuse context may be installed at a time')
        G5DecodeReuse._owner = self
        try:
            self._install()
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
        self._forward_active = False
        self._clear()
        if G5DecodeReuse._owner is self:
            G5DecodeReuse._owner = None
        return False
