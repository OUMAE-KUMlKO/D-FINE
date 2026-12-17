"""Separate native encoder supervision from C's boundary-score supervision.

Weight zero preserves the original pool VFL. Weight one uses native-score VFL
for the original encoder and an isolated corrected-score VFL for the existing
C score MLP. Matching, boxes, normalizer, other losses and inference stay intact.
Set detach_evidence=False to retain C's boundary-evidence gradient while still
isolating its supervision from the native logits and classifier weights.
"""
import torch
from torch.nn import functional as F

from tools.c_native_score_anchor import CNativeScoreAnchor


class CDecoupledScoreContext(CNativeScoreAnchor):
    def __init__(self, model, criterion, weight=1., detach_evidence=True):
        self.last_isolated = self.last_native = self.last_original_corrected = None
        self._recomputing = False
        self.detach_evidence = bool(detach_evidence)
        decoder = getattr(model, 'decoder', None)
        self._score_head = getattr(decoder, 'enc_score_head', None)
        if self._score_head is None:
            self._score_head = getattr(model, 'score', None)
        if self._score_head is None:
            raise ValueError('Expected the original encoder classification head')
        super().__init__(model, criterion, weight=weight)

    def _clear(self):
        super()._clear()
        self._evidence = None

    def _capture_evidence(self, _module, inputs):
        if self._recomputing:
            return
        if self._in_criterion:
            raise RuntimeError('Frontend forward cannot overlap a criterion call')
        self._clear()
        self.last_isolated = self.last_native = self.last_original_corrected = None
        self._evidence = inputs[0].detach() if self.detach_evidence else inputs[0]

    def _prepare(self, module, args, kwargs):
        super()._prepare(module, args, kwargs)
        if self._evidence is None or self._evidence.shape[:2] != self._base_logits.shape[:2]:
            raise ValueError('Captured boundary evidence must align with the original candidate pool')

    def _loss(self, outputs, targets, indices, num_boxes, values=None):
        corrected = self._original_loss(outputs, targets, indices, num_boxes, values=values)
        if outputs['pred_logits'] is not self._encoder_logits:
            return corrected
        self._calls += 1
        if self._calls != 1:
            raise RuntimeError('Encoder candidate-pool VFL must be evaluated exactly once')
        native = self._original_loss(dict(outputs, pred_logits=self._base_logits.float()),
                                     targets, indices, num_boxes, values=values)
        frontend = self.model.frontend
        with torch.autocast(device_type=self._evidence.device.type, enabled=False):
            self._recomputing = True
            try:
                evidence = frontend.boundary_encoder(self._evidence.float())
                delta = frontend.delta_projection(frontend.fusion(evidence))
            finally:
                self._recomputing = False
            logits = self._base_logits.detach().float() + F.linear(
                delta, self._score_head.weight.detach().float(), bias=None)
            isolated_outputs = dict(outputs, pred_logits=logits,
                                    pred_boxes=outputs['pred_boxes'].detach())
            isolated_values = values.detach() if isinstance(values, torch.Tensor) else values
            isolated = self._original_loss(isolated_outputs, targets, indices, num_boxes,
                                           values=isolated_values)
        self.last_native = native['loss_vfl']
        self.last_original_corrected = corrected['loss_vfl']
        self.last_isolated = isolated['loss_vfl']
        if not all(bool(torch.isfinite(value)) for value in
                   (self.last_native, self.last_original_corrected, self.last_isolated)):
            raise RuntimeError('Nonfinite native or corrected C VFL')
        if self.weight == 0:
            mixed = self.last_original_corrected
        elif self.weight == 1:
            mixed = self.last_native + self.last_isolated
        else:
            mixed = ((1-self.weight) * self.last_original_corrected
                     + self.weight * (self.last_native + self.last_isolated))
        self.last_stats = dict(weight=self.weight, encoder_calls=self._calls,
            base_vfl=float(self.last_native.detach()),
            corrected_vfl=float(self.last_original_corrected.detach()),
            isolated_vfl=float(self.last_isolated.detach()), mixed_vfl=float(mixed.detach()),
            evidence_detached=self.detach_evidence, isolated_classifier_weight_detached=True,
            isolated_base_logits_detached=True, shared_matching=True,
            pool_queries=self._base_logits.shape[0] * self._base_logits.shape[1])
        # No arithmetic or graph changes at all in the control's returned VFL.
        return corrected if self.weight == 0 else dict(corrected, loss_vfl=mixed)

    def __enter__(self):
        super().__enter__()
        try:
            self._handles.append(self.model.frontend.boundary_encoder.register_forward_pre_hook(
                self._capture_evidence))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        super().__exit__(*exc)
        self._recomputing = False
