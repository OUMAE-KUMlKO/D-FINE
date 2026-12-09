"""Reuse G5 source preparation during one eval forward with shared evidence.

The six heads receive immutable views of the same encoder source during a
forward. Install after the wide-band, shared-evidence and inference fastpath
contexts. These temporary Python replacements are for one model at a time.
"""

from copy import deepcopy
import sys

import torch


class G5SourcePreparationCache:
    _owner = None
    _HELPERS = ('source_finite', 'sanitize_source')

    def __init__(self, model):
        self.model = model
        self.heads = tuple(model.refiner.heads)
        self._stats = dict(forwards=0, **{name: dict(calls=0, builds=0, hits=0) for name in self._HELPERS})
        self._active = None
        self._restores = []

    def report(self):
        return deepcopy(self._stats)

    def _replace(self, owner, name, value):
        self._restores.append((owner, name, name in vars(owner), vars(owner).get(name)))
        setattr(owner, name, value)

    def _cache_helper(self, name, original):
        def helper(source):
            if self._active is None or source.layout != torch.strided:
                return original(source)
            # Keep versions for regular tensors. Inference tensors are immutable
            # by the shared-evidence forward contract and have no version counter.
            version = None if source.is_inference() else source._version
            key = (source.device, source.dtype, source.data_ptr(), source.shape,
                   source.stride(), source.is_neg(), source.is_conj(), version)
            entries = self._active[name]
            counters = self._stats[name]
            counters['calls'] += 1
            cached = entries.get(key)
            if cached is not None:
                counters['hits'] += 1
                return cached[1]
            result = original(source)
            # Keep the source alive to prevent allocator address reuse in this forward.
            entries[key] = (source, result)
            counters['builds'] += 1
            return result
        return helper

    def __enter__(self):
        if G5SourcePreparationCache._owner is not None:
            raise RuntimeError('Only one G5 source-preparation cache may be installed at a time')
        G5SourcePreparationCache._owner = self
        try:
            head_module = sys.modules[type(self.heads[0]).__module__]
            original_forward = self.model.forward

            def forward(*args, **kwargs):
                previous = self._active
                enabled = (not torch.is_grad_enabled() and not self.model.training
                           and all(not head.training for head in self.heads))
                self._active = {name: {} for name in self._HELPERS} if enabled else None
                if enabled:
                    self._stats['forwards'] += 1
                try:
                    return original_forward(*args, **kwargs)
                finally:
                    self._active = previous

            self._replace(self.model, 'forward', forward)
            for name in self._HELPERS:
                attribute = '_' + name
                self._replace(head_module, attribute, self._cache_helper(name, getattr(head_module, attribute)))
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
        self._active = None
        if G5SourcePreparationCache._owner is self:
            G5SourcePreparationCache._owner = None
        return False
