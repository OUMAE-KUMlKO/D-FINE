"""Compile two pure G5 tensor blocks without compiling detector control flow.

Install after the existing wide/shared/cache contexts. Only the selected
model's FP32 CUDA eval/no-grad head calls are eligible. Module calls, the
core softmax/Integral decoder and all training paths retain their code.
The context supports one model at a time, without concurrent execution.
"""

from copy import deepcopy
import sys

import torch
import torch._dynamo


_HELPERS = (('score_inputs', '_build_score_inputs'),
            ('calibration', '_apply_score_residual'))


def _modules(model):
    return tuple(dict.fromkeys(sys.modules[type(head).__module__]
                               for head in model.refiner.heads))


def restoration_stamp(model):
    """Bindings temporarily replaced by local compilation."""
    return (*(getattr(module, name) for module in _modules(model) for _, name in _HELPERS),
            *(head.forward for head in model.refiner.heads))


class G5LocalTensorFusion:
    _owner = None

    def __init__(self, model, backend='inductor'):
        self.model = model
        self.heads = tuple(model.refiner.heads)
        self.backend = backend
        self._restores = []
        self._active = None
        self._config = None
        self.stats = dict(backend=backend, fullgraph=True, dynamic=False,
            helpers={key: dict(compiled_calls=0, bypasses=0) for key, _ in _HELPERS})

    def report(self):
        return deepcopy(self.stats)

    def _replace(self, owner, name, value):
        existed, previous = name in vars(owner), vars(owner).get(name)
        setattr(owner, name, value)
        self._restores.append((owner, name, existed, previous))

    def _eligible(self, head, args, kwargs):
        if (self.model.training or self.model.refiner.training or head.training
                or torch.is_grad_enabled() or torch.is_autocast_enabled()
                or torch.is_autocast_cpu_enabled()):
            return False
        values = tuple(args[index] if len(args) > index else kwargs.get(name)
                       for index, name in enumerate(('feature_map', 'queries', 'pred_boxes')))
        return all(isinstance(value, torch.Tensor) and value.is_cuda
                   and value.dtype == torch.float32 for value in values)

    def _head_wrapper(self, head, original):
        def forward(*args, **kwargs):
            previous = self._active
            self._active = self._eligible(head, args, kwargs)
            try:
                return original(*args, **kwargs)
            finally:
                self._active = previous
        return forward

    def _helper_wrapper(self, key, original):
        # Compilation is lazy: actual GPU code is built on the first eligible call.
        compiled = torch.compile(original, backend=self.backend, fullgraph=True, dynamic=False)

        def call(*args, **kwargs):
            if self._active is None:
                return original(*args, **kwargs)
            if not self._active:
                self.stats['helpers'][key]['bypasses'] += 1
                return original(*args, **kwargs)
            result = compiled(*args, **kwargs)
            self.stats['helpers'][key]['compiled_calls'] += 1
            return result
        return call

    def __enter__(self):
        if G5LocalTensorFusion._owner is not None:
            raise RuntimeError('Only one G5LocalTensorFusion context may be active')
        G5LocalTensorFusion._owner = self
        try:
            # A graph failure must surface; never silently benchmark eager fallback.
            self._config = torch._dynamo.config.patch(suppress_errors=False)
            self._config.__enter__()
            for module in _modules(self.model):
                for key, name in _HELPERS:
                    self._replace(module, name, self._helper_wrapper(key, getattr(module, name)))
            for head in self.heads:
                self._replace(head, 'forward', self._head_wrapper(head, head.forward))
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
        if self._config is not None:
            self._config.__exit__(exc_type, exc_value, traceback)
            self._config = None
        if G5LocalTensorFusion._owner is self:
            G5LocalTensorFusion._owner = None
