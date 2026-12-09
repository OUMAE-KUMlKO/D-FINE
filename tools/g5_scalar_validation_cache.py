"""Reuse distribution scalar validity only within one eval/no-grad forward.

Install after wide-band, shared-evidence and support/zero fastpath contexts.
Only the original scalar predicate's bool is cached; logits/ref validity is
still evaluated on every call. Keys describe the actual converted FP32 inputs,
including views and PyTorch version counters. Unversioned inference tensors
bypass caching. Inputs must not be changed by untracked writes through .data.

These temporary Python replacements support one model at a time, without
concurrent execution or torch.compile. All entries are cleared at both forward
boundaries, including exceptions.
"""

from copy import deepcopy
import sys

import torch

from tools.shared_g5_inference_fastpath import SharedG5InferenceFastpath


class G5ScalarValidationCache:
    _owner = None

    def __init__(self, model):
        self.model = model
        self.heads = tuple(model.refiner.heads)
        self.stats = dict(forwards=0, scalar_valid=dict(
            calls=0, builds=0, cache_hits=0, bypasses=0))
        self._restores = []
        self._forward_active = False
        self._scalar_cache = {}

    def report(self):
        """Independent counters; builds includes train/grad/unversioned bypasses."""
        return deepcopy(self.stats)

    def _replace(self, owner, name, value):
        existed, previous = name in vars(owner), vars(owner).get(name)
        setattr(owner, name, value)
        self._restores.append((owner, name, existed, previous))

    def _scalar_wrapper(self, original):
        def scalar_valid(up, reg_scale):
            if not self._forward_active:
                return original(up, reg_scale)
            counts = self.stats['scalar_valid']
            counts['calls'] += 1
            key = None
            if (not torch.is_grad_enabled() and not self.model.training
                    and all(not head.training for head in self.heads)):
                up_stamp = SharedG5InferenceFastpath._tensor_stamp(up)
                scale_stamp = SharedG5InferenceFastpath._tensor_stamp(reg_scale)
                if up_stamp is not None and scale_stamp is not None:
                    key = (up_stamp, scale_stamp)
            if key is not None and key in self._scalar_cache:
                counts['cache_hits'] += 1
                return self._scalar_cache[key][0]
            counts['builds'] += 1
            if key is None:
                counts['bypasses'] += 1
            result = original(up, reg_scale)
            if key is not None:
                # Retain the actual inputs so allocator address reuse cannot
                # make a later temporary match an earlier cache entry.
                self._scalar_cache[key] = (result, up, reg_scale)
            return result
        return scalar_valid

    def __enter__(self):
        if G5ScalarValidationCache._owner is not None:
            raise RuntimeError('Only one G5ScalarValidationCache context may be installed at a time')
        G5ScalarValidationCache._owner = self
        try:
            head_module = sys.modules[type(self.heads[0]).__module__]
            prediction_module = sys.modules[head_module.PredictionStripHead.__module__]
            original_forward = self.model.forward

            def forward(*args, **kwargs):
                if self._forward_active:
                    raise RuntimeError('G5 scalar-validation cache does not support nested model forwards')
                self._scalar_cache.clear()
                self._forward_active = True
                self.stats['forwards'] += 1
                try:
                    return original_forward(*args, **kwargs)
                finally:
                    self._forward_active = False
                    self._scalar_cache.clear()

            self._replace(self.model, 'forward', forward)
            self._replace(prediction_module, '_distribution_scalar_valid',
                          self._scalar_wrapper(prediction_module._distribution_scalar_valid))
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
        self._scalar_cache.clear()
        if G5ScalarValidationCache._owner is self:
            G5ScalarValidationCache._owner = None
        return False
