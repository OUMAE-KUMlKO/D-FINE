"""Reuse fixed-reference geometry within one FP32 eval/no-grad model forward.

Install after wide/shared-evidence/support/scalar contexts. Only parent
LayerStripHeads calls with no denoising are eligible. Cache the reference mask
and raw candidate coordinates separately; every layer retains its own logits
validity, final coordinate mask, and full probability calculation.

Versioned source references and scalar inputs use storage/layout/version keys
and are retained until the forward finishes. Converted reference inputs must
alias the recorded parent's exact flattened reference layout. Untracked .data
writes, concurrent execution, and torch.compile are unsupported.

Inference-created references have no version counter and bypass by default.
``allow_fixed_inference_reference=True`` explicitly asserts the validated
current decoder's immutable ref_points_initial contract. It allows reuse only
for that exact source object within the forward, never arbitrary tensors
sharing its storage. Illicit same-forward in-place changes to inference
references cannot be detected under this opt-in contract. Scalar sources still
require normal version counters. All state clears on forward exit or failure.
"""

from copy import deepcopy
import sys

import torch

from tools.shared_g5_inference_fastpath import SharedG5InferenceFastpath


def _prediction_module(model):
    module = sys.modules[type(model.refiner.heads[0]).__module__]
    return sys.modules[module.PredictionStripHead.__module__]


def restoration_stamp(model):
    """Capture exactly the bindings temporarily replaced by this context."""
    prediction = _prediction_module(model)
    return (model.forward, model.refiner.forward,
            prediction._reference_valid, prediction._candidate_positions)


class G5FixedGeometryCache:
    _owner = None

    def __init__(self, model, allow_fixed_inference_reference=False):
        self.model = model
        self.heads = tuple(model.refiner.heads)
        self.allow_fixed_inference_reference = allow_fixed_inference_reference
        self.stats = dict(forwards=0, **{name: dict(
            calls=0, builds=0, cache_hits=0, bypasses=0)
            for name in ('reference_valid', 'candidate_positions')})
        self._restores = []
        self._forward_active = False
        self._reference_cache, self._position_cache = {}, {}
        self._active_sources = None

    def report(self):
        """Independent counters; builds includes uncached/bypassed calls."""
        return deepcopy(self.stats)

    def _clear(self):
        self._reference_cache.clear()
        self._position_cache.clear()
        self._active_sources = None

    def _replace(self, owner, name, value):
        existed, previous = name in vars(owner), vars(owner).get(name)
        setattr(owner, name, value)
        self._restores.append((owner, name, existed, previous))

    @staticmethod
    def _layout(tensor):
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
            return None
        return (tensor.untyped_storage().data_ptr(), tensor.storage_offset(),
                tuple(tensor.shape), tensor.stride(), tensor.dtype, tensor.device,
                tensor.is_conj(), tensor.is_neg())

    def _reference_key(self, refs):
        active = self._active_sources
        if (active is None or not active['eligible'] or torch.is_grad_enabled()
                or self.model.training or self.model.refiner.training
                or any(head.training for head in self.heads)):
            return None
        source = active['refs']
        if self._layout(refs) != active['flat_layout']:
            return None
        stamp = SharedG5InferenceFastpath._tensor_stamp(source)
        if stamp is None:
            if not (self.allow_fixed_inference_reference and source.is_inference()):
                return None
            # Object identity is required in addition to source storage/layout.
            stamp = ('fixed_inference_reference', id(source), self._layout(source))
        return stamp

    def _wrapper(self, name, original, cache):
        def helper(refs, *args):
            if not self._forward_active:
                return original(refs, *args)
            counts = self.stats[name]
            counts['calls'] += 1
            key = self._reference_key(refs)
            active = self._active_sources
            if key is not None and name == 'candidate_positions':
                up = SharedG5InferenceFastpath._tensor_stamp(active['up'])
                scale = SharedG5InferenceFastpath._tensor_stamp(active['scale'])
                support, converted_scale = args
                if (up is None or scale is None or support.dtype != torch.float32
                        or converted_scale.dtype != torch.float32):
                    key = None
                else:
                    key = (key, up, scale, tuple(support.shape), support.dtype,
                           support.device)
            if key is not None and key in cache:
                counts['cache_hits'] += 1
                return cache[key][0]
            counts['builds'] += 1
            if key is None:
                counts['bypasses'] += 1
            result = original(refs, *args)
            if key is not None:
                # Hold actual sources alive against allocator address reuse.
                cache[key] = (result, active['refs'], active['up'], active['scale'])
            return result
        return helper

    def __enter__(self):
        if G5FixedGeometryCache._owner is not None:
            raise RuntimeError('Only one G5FixedGeometryCache context may be installed at a time')
        G5FixedGeometryCache._owner = self
        try:
            prediction = _prediction_module(self.model)
            original_forward, original_refiner = self.model.forward, self.model.refiner.forward

            def forward(*args, **kwargs):
                if self._forward_active:
                    raise RuntimeError('G5 fixed geometry cache does not support nested model forwards')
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
                refs, corners = distribution['ref_points'], distribution['pred_corners']
                flat_layout = None
                eligible = (not distribution.get('num_denoising', 1)
                            and isinstance(refs, torch.Tensor) and refs.dtype == torch.float32
                            and refs.ndim == 3 and refs.shape[-1] == 4
                            and isinstance(corners, torch.Tensor) and corners.dtype == torch.float32
                            and not torch.is_autocast_enabled()
                            and not torch.is_autocast_cpu_enabled())
                if eligible:
                    try:
                        flat_layout = self._layout(refs.view(-1, 4))
                    except RuntimeError:
                        eligible = False
                previous = self._active_sources
                self._active_sources = dict(refs=refs, up=distribution['up'],
                    scale=distribution['reg_scale'], flat_layout=flat_layout, eligible=eligible)
                try:
                    return original_refiner(layer_index, feature, queries, boxes,
                                            image_size, distribution, *args, **kwargs)
                finally:
                    self._active_sources = previous

            self._replace(self.model, 'forward', forward)
            self._replace(self.model.refiner, 'forward', refiner)
            self._replace(prediction, '_reference_valid', self._wrapper(
                'reference_valid', prediction._reference_valid, self._reference_cache))
            self._replace(prediction, '_candidate_positions', self._wrapper(
                'candidate_positions', prediction._candidate_positions, self._position_cache))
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
        if G5FixedGeometryCache._owner is self:
            G5FixedGeometryCache._owner = None
        return False
