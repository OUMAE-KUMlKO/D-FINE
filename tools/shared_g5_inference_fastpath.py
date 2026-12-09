"""Reversible inference-only caches for the original shared G5 algorithms.

Install after ``G5CacheDiagnostic(model, 'shared_evidence')``. Support tensors
are reused only within one model forward; each head's original ``zero_loss``
result is reused while its parameters remain unchanged. No formula changes or
replacement zero constants are used. Installation may precede no_grad or
inference_mode, but actual execution must use one of those modes.

Versioned distribution inputs are converted with the original FP32 expression
once per source version and forward. This keeps integer reg_scale conversions
versioned even when the surrounding forward runs under inference_mode.

This patches Python call sites and supports one model at a time, without
concurrent execution or torch.compile. Parameter changes must use operations
tracked by PyTorch version counters (not untracked writes through .data).
"""

from copy import deepcopy
import sys

import torch


class SharedG5InferenceFastpath:
    _owner = None
    _COUNTERS = ('calls', 'builds', 'cache_hits', 'bypasses')

    def __init__(self, model, cache_support=True, cache_zero=True):
        self.model = model
        self.cache_support = cache_support
        self.cache_zero = cache_zero
        self.heads = list(model.refiner.heads)
        if len(self.heads) != 6:
            raise ValueError('Shared G5 fastpath requires six layer heads')
        self.stats = {
            'cache_support': bool(cache_support), 'cache_zero': bool(cache_zero),
            'forwards': 0,
            'support': dict.fromkeys(self._COUNTERS, 0),
            'zero': dict.fromkeys(self._COUNTERS, 0),
            'layers': [dict.fromkeys(self._COUNTERS, 0) for _ in self.heads],
        }
        self._restores = []
        self._forward_active = False
        self._support_cache = {}
        self._input_cache = {}
        self._zero_cache = {}

    def report(self):
        """Independent JSON counters; builds includes uncached/bypassed calls."""
        return deepcopy(self.stats)

    def _require_eval(self):
        if self.model.training or any(head.training for head in self.heads):
            raise RuntimeError('Shared G5 fastpath requires eval mode')

    def _require_inference(self):
        self._require_eval()
        if torch.is_grad_enabled():
            raise RuntimeError('Shared G5 fastpath requires no_grad or inference_mode during execution')

    @staticmethod
    def _tensor_stamp(tensor):
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                or tensor.is_inference()):
            return None
        try:
            version = tensor._version
        except RuntimeError:
            # Inference-created tensors have no version counter; never assume
            # they are immutable, including within a single model forward.
            return None
        return (tensor.untyped_storage().data_ptr(), tensor.storage_offset(),
                version, tuple(tensor.shape), tensor.stride(), tensor.device,
                tensor.dtype, tensor.is_conj(), tensor.is_neg())

    def _replace(self, owner, name, value):
        existed = name in vars(owner)
        previous = vars(owner).get(name)
        setattr(owner, name, value)
        self._restores.append((owner, name, existed, previous))

    def _support_wrapper(self, original):
        def weighting_function(reg_max, up, reg_scale, deploy=False):
            if not self._forward_active:
                return original(reg_max, up, reg_scale, deploy=deploy)
            self._require_inference()
            counts = self.stats['support']
            counts['calls'] += 1
            key = None
            if self.cache_support and type(reg_max) is int and type(deploy) is bool:
                up_stamp = self._tensor_stamp(up)
                scale_stamp = self._tensor_stamp(reg_scale)
                if up_stamp is not None and scale_stamp is not None:
                    key = (original, reg_max, up_stamp, scale_stamp, deploy)
            if key is not None and key in self._support_cache:
                counts['cache_hits'] += 1
                return self._support_cache[key][0]
            counts['builds'] += 1
            if key is None:
                counts['bypasses'] += 1
            result = original(reg_max, up, reg_scale, deploy=deploy)
            if key is not None:
                # Keep inputs alive: a later temporary must never reuse their
                # allocator address and accidentally match this cache entry.
                self._support_cache[key] = (result, up, reg_scale)
            return result
        return weighting_function

    def _zero_wrapper(self, layer, head, original):
        def zero_loss():
            self._require_inference()
            counts = self.stats['zero']
            layer_counts = self.stats['layers'][layer]
            counts['calls'] += 1
            layer_counts['calls'] += 1
            key = None
            parameters = ()
            if self.cache_zero:
                parameters = tuple(head.parameters())
                stamps = tuple(self._tensor_stamp(parameter) for parameter in parameters)
                if all(stamp is not None for stamp in stamps):
                    key = tuple((id(parameter), stamp)
                                for parameter, stamp in zip(parameters, stamps))
            cached = self._zero_cache.get(layer)
            if key is not None and cached is not None and cached[0] == key:
                counts['cache_hits'] += 1
                layer_counts['cache_hits'] += 1
                return cached[1]
            counts['builds'] += 1
            layer_counts['builds'] += 1
            if key is None:
                counts['bypasses'] += 1
                layer_counts['bypasses'] += 1
            result = original()
            if key is not None:
                self._zero_cache[layer] = (key, result, parameters)
            else:
                self._zero_cache.pop(layer, None)
            return result
        return zero_loss

    def _head_wrapper(self, original):
        def head_forward(feature_map, queries, pred_boxes, image_size, distribution):
            if self._forward_active and distribution is not None:
                self._require_inference()
                distribution = dict(distribution)
                for name in ('up', 'reg_scale'):
                    source = distribution.get(name)
                    stamp = self._tensor_stamp(source)
                    if stamp is None:
                        continue
                    key = (id(source), stamp, feature_map.device)
                    if key not in self._input_cache:
                        # Same conversion as both original head call sites,
                        # without creating an unversioned inference tensor.
                        with torch.inference_mode(False), torch.no_grad():
                            converted = torch.as_tensor(source, device=feature_map.device)
                            converted = converted.detach().float().reshape(-1)
                        self._input_cache[key] = (converted, source)
                    distribution[name] = self._input_cache[key][0]
            return original(feature_map, queries, pred_boxes, image_size, distribution)
        return head_forward

    def _install(self):
        head_module = sys.modules[type(self.heads[0]).__module__]
        prediction_module = sys.modules[head_module.PredictionStripHead.__module__]
        original_forward = self.model.forward

        def model_forward(*args, **kwargs):
            self._require_inference()
            if self._forward_active:
                raise RuntimeError('Shared G5 fastpath does not support nested model forwards')
            self._support_cache.clear()
            self._input_cache.clear()
            self._forward_active = True
            self.stats['forwards'] += 1
            try:
                return original_forward(*args, **kwargs)
            finally:
                self._forward_active = False
                self._support_cache.clear()
                self._input_cache.clear()

        self._replace(self.model, 'forward', model_forward)
        for module in (head_module, prediction_module):
            self._replace(module, 'weighting_function', self._support_wrapper(module.weighting_function))
        for layer, head in enumerate(self.heads):
            if self.cache_support:
                self._replace(head, 'forward', self._head_wrapper(head.forward))
            self._replace(head, 'zero_loss', self._zero_wrapper(layer, head, head.zero_loss))

    def __enter__(self):
        self._require_eval()
        if SharedG5InferenceFastpath._owner is not None:
            raise RuntimeError('Only one SharedG5InferenceFastpath context may be installed at a time')
        SharedG5InferenceFastpath._owner = self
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
        self._support_cache.clear()
        self._input_cache.clear()
        self._zero_cache.clear()
        if SharedG5InferenceFastpath._owner is self:
            SharedG5InferenceFastpath._owner = None
        return False
