"""Compile only wide-band gather/interpolation/mask/layout preparation.

Enter before the wide/shared/fixed contexts, in either order relative to
G5CoreTailFusion. The original edge_fusion module and its GEMM remain outside
the graph. This context touches no head methods or checkpoint parameters.
Only calls inside this model's FP32 eval/no-grad forward use the fused helper;
other calls retain the original helper. Compilation errors always propagate.

The default lazy GPU compiler uses fullgraph=True and dynamic=True. The eager
backend is also useful for CPU graph-capture verification, and setting
compile_readout=False executes the exact original pure tensor helper.
"""

from copy import deepcopy

import torch

from . import g5_wide_band


class G5BandReadoutFusion:
    _owner = None

    def __init__(self, model, compile_readout=True, backend='inductor'):
        self.model = model
        self.heads = tuple(model.refiner.heads)
        self.compile_readout = bool(compile_readout)
        self.backend = backend
        self._restores = []
        self._config = None
        self._forward_active = False
        self.stats = dict(compile_readout=self.compile_readout, backend=backend,
            fullgraph=True, dynamic=True, compiled_calls=0, eager_calls=0, bypasses=0)

    def report(self):
        return deepcopy(self.stats)

    def _replace(self, owner, name, value):
        self._restores.append((owner, name, name in vars(owner), vars(owner).get(name)))
        setattr(owner, name, value)

    def _eligible(self, pooled, target_fraction, target_valid, interval_count):
        if (self.model.training or any(head.training for head in self.heads)
                or torch.is_grad_enabled() or torch.is_autocast_enabled()
                or torch.is_autocast_cpu_enabled()):
            return False
        values = (pooled, target_fraction, target_valid, interval_count)
        if any(not isinstance(value, torch.Tensor) for value in values):
            return False
        return (pooled.dtype == target_fraction.dtype == torch.float32
                and target_valid.dtype == torch.bool and interval_count.dtype == torch.int64
                and all(value.device == pooled.device for value in values[1:]))

    def __enter__(self):
        if G5BandReadoutFusion._owner is not None:
            raise RuntimeError('Only one G5BandReadoutFusion context may be active')
        G5BandReadoutFusion._owner = self
        try:
            original = g5_wide_band._readout_features
            core = original
            if self.compile_readout:
                import torch._dynamo
                self._config = torch._dynamo.config.patch(suppress_errors=False)
                self._config.__enter__()
                core = torch.compile(original, backend=self.backend,
                                     fullgraph=True, dynamic=True)
            original_forward = self.model.forward

            def forward(*args, **kwargs):
                if self._forward_active:
                    raise RuntimeError('G5 readout fusion does not support nested model forwards')
                self._forward_active = True
                try:
                    return original_forward(*args, **kwargs)
                finally:
                    self._forward_active = False

            def readout(pooled, target_fraction, target_valid, interval_count):
                args = (pooled, target_fraction, target_valid, interval_count)
                if not self._forward_active:
                    return original(*args)
                if not self._eligible(*args):
                    self.stats['bypasses'] += 1
                    return original(*args)
                result = core(*args)
                self.stats['compiled_calls' if self.compile_readout else 'eager_calls'] += 1
                return result

            self._replace(self.model, 'forward', forward)
            self._replace(g5_wide_band, '_readout_features', readout)
        except BaseException:
            import sys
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
        if self._config is not None:
            self._config.__exit__(exc_type, exc_value, traceback)
            self._config = None
        if G5BandReadoutFusion._owner is self:
            G5BandReadoutFusion._owner = None
        return False
