"""Bounded C proposal geometry from already computed boundary evidence."""

import torch
from torch import nn


class CoarseBoundaryGeometryHead(nn.Module):
    def __init__(self, evidence_dim=32, normal=3):
        super().__init__()
        self.readout = nn.Linear(4 * normal * evidence_dim, 4)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, evidence_flat, coarse_unact, image_wh):
        with torch.autocast(device_type=evidence_flat.device.type, enabled=False):
            old_unact = coarse_unact.detach().float()
            base_boxes = old_unact.sigmoid()
            image_wh = image_wh.detach().float()
            half_size = (base_boxes[..., 2:] / 2 - 1e-6).clamp(min=0)
            size_limit = torch.minimum(half_size, 4. / image_wh)
            limit = size_limit[..., [0, 0, 1, 1]]
            delta = self.readout(evidence_flat.detach().float()).tanh() * limit
            left, right, top, bottom = delta.unbind(-1)
            box_delta = torch.stack(((left + right) / 2, (top + bottom) / 2,
                                     right - left, bottom - top), -1)
            desired_boxes = base_boxes + box_delta
            desired_clamped = desired_boxes.clamp(1e-6, 1 - 1e-6)
            base_clamped = base_boxes.clamp(1e-6, 1 - 1e-6)
            # Subtract before adding to retain the original unact bits at zero.
            unact = old_unact + (torch.logit(desired_clamped) - torch.logit(base_clamped))
            boxes = unact.sigmoid()
            actual = boxes - base_boxes
            dx, dy, dw, dh = actual.unbind(-1)
            actual_edges = torch.stack((dx - dw / 2, dx + dw / 2,
                                        dy - dh / 2, dy + dh / 2), -1)
            edge_scale = image_wh[[0, 0, 1, 1]]
            return {
                'boxes': boxes, 'unact': unact,
                'delta_pixels': delta * edge_scale,
                'actual_delta_pixels': actual_edges * edge_scale,
                'limit_pixels': limit * edge_scale,
                'clamped_mask': desired_boxes != desired_clamped,
                'valid': (torch.isfinite(unact).all(-1) & torch.isfinite(boxes).all(-1)
                          & (boxes[..., 2:] > 0).all(-1)),
            }


class CoarseBoundaryGeometryContext:
    """Replace only C output geometry after its original scores and selection.

    Temporary hooks are local to one model. The head remains registered after
    close, while all captured forward tensors are released.
    """
    def __init__(self, model, head):
        self.model, self.frontend, self.head = model, model.frontend, head
        existing = getattr(self.frontend, 'coarse_geometry_head', None)
        if existing is not None and existing is not head:
            raise ValueError('A different coarse geometry head is already registered')
        self.frontend.coarse_geometry_head = head
        self.enabled = True
        self._handles = []
        self._clear()

    def _clear(self):
        self._evidence = self._bbox_output = self._anchors = self._image_wh = None
        self._old_unact = None
        self.original_pool = self.pool = self.geometry = None
        self.original_output = self.output = None

    def _prepare(self, _module, args):
        self._clear()
        memory, _logits, anchors, feature, bbox_head = args[:5]
        if bbox_head is not self.model.decoder.enc_bbox_head:
            raise RuntimeError('The observed bbox head is not decoder.enc_bbox_head')
        self._anchors = anchors.expand(memory.shape[0], -1, -1).detach()
        self._image_wh = feature.new_tensor(
            [feature.shape[-1] * self.frontend.feature_stride,
             feature.shape[-2] * self.frontend.feature_stride], dtype=torch.float32).detach()

    def _capture_evidence(self, _module, args):
        self._evidence = args[0].detach()

    def _capture_bbox(self, _module, _args, output):
        self._bbox_output = output.detach()

    def _modify_geometry(self, _module, _args, output):
        self.original_output = output
        self.original_pool = output['pool']
        ids = self.original_pool['ids']
        selected = self.original_pool['selected_local']
        anchors = self._anchors.gather(1, ids[..., None].expand(-1, -1, 4))
        self._old_unact = (self._bbox_output + anchors).detach()
        if not torch.equal(self._old_unact.sigmoid(), self.original_pool['boxes']):
            raise RuntimeError('Reconstructed native coarse boxes do not match the C pool')
        old_selected = self._old_unact.gather(1, selected[..., None].expand(-1, -1, 4))
        if not torch.equal(old_selected, output['boxes_unact']):
            raise RuntimeError('Reconstructed native references do not match selected queries')
        self.pool, self.output = self.original_pool, output
        if not self.enabled:
            return None
        self.geometry = self.head(*self.inputs())
        self.pool = dict(self.original_pool, boxes=self.geometry['boxes'])
        self.output = dict(output, pool=self.pool, enc_boxes=self.geometry['boxes'],
                           boxes_unact=self.geometry['unact'].gather(
                               1, selected[..., None].expand(-1, -1, 4)).detach())
        return self.output

    def inputs(self):
        if self._evidence is None or self._old_unact is None:
            raise RuntimeError('Run a fresh model forward to capture C geometry inputs')
        return self._evidence.detach(), self._old_unact.detach(), self._image_wh.detach()

    def __enter__(self):
        if self._handles:
            raise RuntimeError('Coarse geometry context is already active')
        self._clear()
        self._handles = [
            self.frontend.register_forward_pre_hook(self._prepare),
            self.frontend.boundary_encoder.register_forward_pre_hook(self._capture_evidence),
            self.model.decoder.enc_bbox_head.register_forward_hook(self._capture_bbox),
            self.frontend.register_forward_hook(self._modify_geometry),
        ]
        return self

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._clear()

    def __exit__(self, *_):
        self.close()
