"""Extra shallow boundary evidence confined to C scoring, with a resolution control."""

import torch
from torch import nn
from torch.nn import functional as F


class FineBoundaryResidual(nn.Module):
    def __init__(self, coarse=False, in_channels=128, evidence_dim=32, along=3, normal=3):
        super().__init__()
        self.coarse = bool(coarse)
        self.evidence_dim, self.along, self.normal = evidence_dim, along, normal
        self.projection = nn.Conv2d(in_channels, evidence_dim, 1, bias=False)
        self.readout = nn.Linear(4 * normal * evidence_dim, evidence_dim, bias=True)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, feature, grid, valid):
        with torch.autocast(device_type=feature.device.type, enabled=False):
            feature = feature.float()
            if self.coarse:
                feature = F.avg_pool2d(feature, 2, 2)
            sampled = F.grid_sample(self.projection(feature), grid.float() * 2 - 1,
                                    mode='bilinear', padding_mode='zeros', align_corners=False)
            batch, count = grid.shape[:2]
            sampled = sampled.permute(0, 2, 3, 1).reshape(
                batch, count, 4, self.along, self.normal, self.evidence_dim)
            sampled = sampled * valid[..., None]
            evidence = sampled.sum(3) / valid.sum(3).clamp(min=1)[..., None]
            return self.readout(evidence.flatten(2))


class FineBoundaryContext:
    """Capture stage0 and native C coordinates; alter only C's encoded score evidence.

    The registered head persists after close. All temporary hooks and the grid
    override are removed, and cached tensors are released. Separate models can
    have active contexts simultaneously.
    """
    def __init__(self, model, head):
        self.model, self.frontend, self.head = model, model.frontend, head
        existing = getattr(self.frontend, 'fine_evidence_head', None)
        if existing is not None and existing is not head:
            raise ValueError('A different fine boundary head is already registered')
        self.frontend.fine_evidence_head = head
        self.enabled = True
        self._handles = []
        self._clear()

    def _clear(self):
        self._feature = self._grid = self._valid = self._encoded = self.pool = None

    def _capture_stage(self, _module, _args, output):
        self._clear()
        self._feature = output.detach()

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
        if any(value is None for value in (self._feature, self._grid, self._valid)):
            raise RuntimeError('Run a fresh model forward to capture stage0 and the C grid')
        return self._feature.detach(), self._grid.detach(), self._valid.detach()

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
            raise RuntimeError('Fine boundary context is already active')
        self._clear()
        front = self.frontend
        self._had_grid_override = '_boundary_grid' in vars(front)
        self._old_grid_override = vars(front).get('_boundary_grid')
        self._original_grid = front._boundary_grid

        def capture_grid(*args, **kwargs):
            grid, valid = self._original_grid(*args, **kwargs)
            self._grid, self._valid = grid.detach(), valid.detach()
            return grid, valid

        front._boundary_grid = capture_grid
        self._handles = [
            self.model.backbone.stages[0].register_forward_hook(self._capture_stage),
            front.boundary_encoder.register_forward_hook(self._modify_encoded),
            front.register_forward_hook(self._capture_pool),
        ]
        return self

    def close(self):
        if self._handles:
            for handle in self._handles:
                handle.remove()
            self._handles = []
            if self._had_grid_override:
                self.frontend._boundary_grid = self._old_grid_override
            else:
                delattr(self.frontend, '_boundary_grid')
            self._original_grid = self._old_grid_override = None
        self._clear()

    def __exit__(self, *_):
        self.close()
