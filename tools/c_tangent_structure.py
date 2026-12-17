"""C-only residual from existing tangent samples, with a pooled-information control."""

import torch
from torch import nn
from torch.nn import functional as F


class TangentStructureResidual(nn.Module):
    def __init__(self, pooled=False, evidence_dim=32, along=3, normal=3):
        super().__init__()
        self.pooled = bool(pooled)
        self.readout = nn.Linear(4 * along * normal * evidence_dim, evidence_dim, bias=True)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, samples, valid):
        with torch.autocast(device_type=samples.device.type, enabled=False):
            values = samples.float() * valid[..., None]
            if self.pooled:
                mean = values.sum(3) / valid.sum(3).clamp(min=1)[..., None]
                values = mean.unsqueeze(3).expand_as(values) * valid[..., None]
            return self.readout(values.flatten(2))


class TangentStructureContext:
    """Observe native samples and modify only the C boundary encoder output.

    The head stays registered after close. Temporary method overrides and hooks
    belong to this frontend alone, so contexts on distinct models may coexist.
    """
    def __init__(self, model, head):
        self.model, self.frontend, self.head = model, model.frontend, head
        existing = getattr(self.frontend, 'tangent_structure_head', None)
        if existing is not None and existing is not head:
            raise ValueError('A different tangent structure head is already registered')
        self.frontend.tangent_structure_head = head
        self.enabled = True
        self._handles = []
        self._clear()

    def _clear(self):
        self._samples = self._valid = self._encoded = self.pool = None
        self.structured_calls = 0

    def _prepare(self, _module, _args):
        self._clear()

    def _modify_encoded(self, _module, _args, output):
        self._encoded = output.detach()
        if not self.enabled:
            return None
        residual = self.head(*self.inputs())
        return output + residual.to(output.dtype)

    def _capture_pool(self, _module, _args, output):
        self.pool = {key: value.detach() if isinstance(value, torch.Tensor) else value
                     for key, value in output['pool'].items()}

    def inputs(self):
        if self._samples is None or self._valid is None:
            raise RuntimeError('Run a fresh model forward to capture native tangent samples')
        return self._samples.detach(), self._valid.detach()

    def classify(self, residual):
        if self._encoded is None or self.pool is None:
            raise RuntimeError('Run a fresh model forward before recomputing C scores')
        with torch.autocast(device_type=residual.device.type, enabled=False):
            encoded = self._encoded.float() + residual.float()
            delta = self.frontend.delta_projection(self.frontend.fusion(encoded))
            return self.pool['base_logits'].float() + F.linear(
                delta, self.model.decoder.enc_score_head.weight.detach().float(), bias=None)

    def __enter__(self):
        if self._handles:
            raise RuntimeError('Tangent structure context is already active')
        self._clear()
        front = self.frontend
        self._had_override = '_structured_boundary_evidence' in vars(front)
        self._previous_override = vars(front).get('_structured_boundary_evidence')
        self._original_structured = front._structured_boundary_evidence

        def capture_samples(*args, **kwargs):
            self.structured_calls += 1
            requested_samples = kwargs.get('return_samples', args[4] if len(args) > 4 else False)
            if len(args) > 4:
                args = list(args)
                args[4] = True
            else:
                kwargs = dict(kwargs, return_samples=True)
            result = self._original_structured(*args, **kwargs)
            self._samples, self._valid = result[1].detach(), result[2].detach()
            return result if requested_samples else result[0]

        front._structured_boundary_evidence = capture_samples
        self._handles = [
            front.register_forward_pre_hook(self._prepare),
            front.boundary_encoder.register_forward_hook(self._modify_encoded),
            front.register_forward_hook(self._capture_pool),
        ]
        return self

    def close(self):
        if self._handles:
            for handle in self._handles:
                handle.remove()
            self._handles = []
            if self._had_override:
                self.frontend._structured_boundary_evidence = self._previous_override
            else:
                delattr(self.frontend, '_structured_boundary_evidence')
            self._original_structured = self._previous_override = None
        self._clear()

    def __exit__(self, *_):
        self.close()
