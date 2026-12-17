"""Train C's existing score MLP against detached final-decoder quality.

Only the selected candidates enter the auxiliary objective. The original pool
loss and every decoder loss remain unchanged, as do all inference operations.
"""
import math

import torch
from torch.nn import functional as F

from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy, box_iou


class CFinalQualityContext:
    def __init__(self, model, criterion, weight=.1):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError('Auxiliary weight must be finite and nonnegative')
        if not model.frontend.use_boundary_score or 'vfl' not in criterion.losses:
            raise ValueError('Expected the original C scoring frontend and VFL criterion')
        self.model, self.criterion, self.weight = model, criterion, float(weight)
        self.last_auxiliary = self.last_selected_original = None
        self.last_stats = {}
        self.criterion_calls = self.encoder_calls = self.final_calls = 0
        self._handles = []
        self._active = self._recomputing = False
        self._clear()

    def _clear(self):
        self._evidence = self._pool = self._outputs = self._targets = None
        self._final_logits = self._encoder_logits = None
        self._final_indices = self._encoder_indices = None
        self._normalizer = self._encoder_normalizer = None
        self._final_calls = self._encoder_calls = 0
        self._in_criterion = False

    def _capture_evidence(self, _module, inputs):
        if self._recomputing:
            return
        if self._in_criterion:
            raise RuntimeError('Frontend forward cannot overlap a criterion call')
        self._clear()
        self.last_auxiliary = self.last_selected_original = None
        self._evidence = inputs[0].detach()

    def _capture_frontend(self, _module, _inputs, output):
        self._pool = {key: output['pool'][key].detach()
                      for key in ('base_logits', 'boxes', 'selected_local')}

    def _prepare(self, _module, args, kwargs):
        if self._pool is None or self._evidence is None:
            raise RuntimeError('Run a fresh frontend forward before every quality criterion call')
        self._in_criterion = True
        self.last_stats = {}
        outputs = args[0] if args else kwargs['outputs']
        targets = args[1] if len(args) > 1 else kwargs['targets']
        encoder = outputs.get('enc_aux_outputs', [])
        if len(encoder) != 1 or outputs.get('enc_meta', {}).get('class_agnostic', False):
            raise ValueError('Expected one class-aware candidate-pool output')
        selected = self._pool['selected_local']
        mapped = outputs.get('enc_meta', {}).get('selected_indices')
        if (mapped is None or not torch.equal(selected, mapped)
                or tuple(selected.shape) != tuple(outputs['pred_logits'].shape[:2])
                or self._pool['base_logits'].shape != encoder[0]['pred_logits'].shape):
            raise ValueError('Final queries, selected pool indices and encoder logits must align')
        self._outputs, self._targets = outputs, targets
        self._final_logits = outputs['pred_logits']
        self._encoder_logits = encoder[0]['pred_logits']

    def _loss(self, outputs, targets, indices, num_boxes, values=None):
        result = self._original_loss(outputs, targets, indices, num_boxes, values=values)
        logits = outputs['pred_logits']
        if logits is self._final_logits:
            self._final_calls += 1
            self._final_indices = [(src.detach().clone(), dst.detach().clone()) for src, dst in indices]
            self._normalizer = num_boxes
        elif logits is self._encoder_logits:
            self._encoder_calls += 1
            self._encoder_indices = [(src.detach().clone(), dst.detach().clone()) for src, dst in indices]
            self._encoder_normalizer = num_boxes
        return result

    @torch.no_grad()
    def _target_info(self, boxes, indices):
        batch, count = boxes.shape[:2]
        matched = torch.full((batch, count), -1, dtype=torch.long, device=boxes.device)
        labels = matched.clone()
        quality = boxes.new_zeros((batch, count))
        for i, ((src, dst), target) in enumerate(zip(indices, self._targets)):
            src, dst = src.to(boxes.device), dst.to(boxes.device)
            matched[i, src] = dst
            labels[i, src] = target['labels'][dst]
            quality[i, src] = box_iou(box_cxcywh_to_xyxy(boxes[i, src]),
                                     box_cxcywh_to_xyxy(target['boxes'][dst]))[0].diag()
        return matched, labels, quality

    def _selected_encoder_indices(self):
        selected = self._pool['selected_local']
        inverse = selected.new_full(self._pool['base_logits'].shape[:2], -1)
        inverse.scatter_(1, selected, torch.arange(selected.shape[1], device=selected.device)[None].expand_as(selected))
        result = []
        for i, (src, dst) in enumerate(self._encoder_indices):
            src, dst = src.to(selected.device), dst.to(selected.device)
            query = inverse[i, src]
            valid = query >= 0
            result.append((query[valid], dst[valid]))
        return result

    @torch.no_grad()
    def _target_stats(self, selected_boxes, selected_indices):
        old_gt, old_label, old_quality = self._target_info(selected_boxes, selected_indices)
        final_gt, final_label, quality = self._target_info(self._outputs['pred_boxes'].detach().float(),
                                                         self._final_indices)
        old_pos, positive = old_gt >= 0, final_gt >= 0
        both, union = old_pos & positive, old_pos | positive
        selected = self._pool['selected_local']
        comparable = changed = 0
        for i, ((pool_src, pool_gt), (query_src, query_gt), target) in enumerate(zip(
                self._encoder_indices, self._final_indices, self._targets)):
            old = selected.new_full((len(target['labels']),), -1)
            new = old.clone()
            old[pool_gt.to(old.device)] = pool_src.to(old.device)
            new[query_gt.to(old.device)] = selected[i, query_src.to(old.device)]
            valid = (old >= 0) & (new >= 0)
            comparable += int(valid.sum())
            changed += int(((old != new) & valid).sum())
        old_scores = F.one_hot(old_label.clamp(min=0), self.criterion.num_classes) * old_quality[..., None]
        scores = F.one_hot(final_label.clamp(min=0), self.criterion.num_classes) * quality[..., None]
        quality_l1 = float((quality - old_quality).abs().sum())
        return dict(images=selected.shape[0], selected_queries=selected.numel(),
            pool_queries=self._pool['base_logits'].shape[0] * self._pool['base_logits'].shape[1],
            encoder_selected_positives=int(old_pos.sum()), final_positives=int(positive.sum()),
            negative_to_positive=int((positive & ~old_pos).sum()),
            positive_to_negative=int((old_pos & ~positive).sum()), both_positive=int(both.sum()),
            changed_gt=int(((old_gt != final_gt) & both).sum()),
            changed_class=int(((old_label != final_label) & both).sum()),
            changed_label_candidates=int(((old_label != final_label) & union).sum()),
            changed_quality_candidates=int(((quality-old_quality).abs().gt(1e-6) & union).sum()),
            comparable_final_gt=comparable, changed_gt_candidate=changed,
            positive_union=int(union.sum()), quality_l1=quality_l1,
            mean_quality_change=quality_l1 / max(int(union.sum()), 1),
            target_l1=float((scores-old_scores).abs().sum()),
            encoder_calls=self._encoder_calls, final_calls=self._final_calls)

    def _finish(self, _module, _args, _kwargs, losses):
        if losses is None:
            self._clear()
            return None
        try:
            if self._final_calls != 1 or self._encoder_calls != 1:
                raise RuntimeError('Expected exactly one final VFL and one pool VFL call')
            if self._normalizer != self._encoder_normalizer:
                raise RuntimeError('Final and encoder VFL normalizers must agree')
            selected = self._pool['selected_local']
            selected_boxes = self._pool['boxes'].gather(1, selected[..., None].expand(-1, -1, 4)).float()
            selected_indices = self._selected_encoder_indices()
            self.last_stats = self._target_stats(selected_boxes, selected_indices)
            if self.weight == 0:
                self.last_auxiliary = self._final_logits.new_zeros(())
                self.last_selected_original = self._final_logits.new_zeros(())
            else:
                with torch.autocast(device_type=self._evidence.device.type, enabled=False):
                    inputs = self._evidence.gather(1, selected[..., None].expand(-1, -1, self._evidence.shape[-1])).float()
                    frontend = self.model.frontend
                    self._recomputing = True
                    try:
                        delta = frontend.delta_projection(frontend.fusion(frontend.boundary_encoder(inputs)))
                    finally:
                        self._recomputing = False
                    base = self._pool['base_logits'].gather(1, selected[..., None].expand(-1, -1, self.criterion.num_classes)).float()
                    logits = base + F.linear(delta, self.model.decoder.enc_score_head.weight.detach().float(), bias=None)
                    auxiliary = self._original_loss(dict(pred_logits=logits,
                        pred_boxes=self._outputs['pred_boxes'].detach().float()), self._targets,
                        self._final_indices, self._normalizer)['loss_vfl']
                    selected_original = self._original_loss(dict(pred_logits=logits,
                        pred_boxes=selected_boxes), self._targets, selected_indices,
                        self._encoder_normalizer)['loss_vfl']
                if not bool(torch.isfinite(auxiliary)) or not bool(torch.isfinite(selected_original)):
                    raise RuntimeError('Nonfinite C final-quality or selected-original VFL')
                self.last_auxiliary, self.last_selected_original = auxiliary, selected_original
            weighted = self.last_auxiliary * self.weight if self.weight else self.last_auxiliary
            self.last_stats.update(weight=self.weight, auxiliary_vfl=float(self.last_auxiliary.detach()),
                selected_original_vfl=float(self.last_selected_original.detach()),
                weighted_auxiliary_vfl=float(weighted.detach()))
            self.criterion_calls += 1
            self.final_calls += self._final_calls
            self.encoder_calls += self._encoder_calls
            return dict(losses, loss_c_final_quality=weighted)
        finally:
            self._clear()

    def report(self):
        return dict(weight=self.weight, criterion_calls=self.criterion_calls,
                    final_calls=self.final_calls, encoder_calls=self.encoder_calls,
                    last_stats=dict(self.last_stats))

    def __enter__(self):
        if self._active:
            raise RuntimeError('Do not enter the same quality context twice')
        self._active = True
        self._had_override = 'loss_labels_vfl' in vars(self.criterion)
        self._previous_override = vars(self.criterion).get('loss_labels_vfl')
        self._original_loss = self.criterion.loss_labels_vfl
        try:
            self.criterion.loss_labels_vfl = self._loss
            self._handles.append(self.model.frontend.boundary_encoder.register_forward_pre_hook(self._capture_evidence))
            self._handles.append(self.model.frontend.register_forward_hook(self._capture_frontend))
            self._handles.append(self.criterion.register_forward_pre_hook(self._prepare, with_kwargs=True))
            self._handles.append(self.criterion.register_forward_hook(self._finish, with_kwargs=True, always_call=True))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        if self._active:
            if self._had_override:
                self.criterion.loss_labels_vfl = self._previous_override
            else:
                del self.criterion.loss_labels_vfl
        self._active = self._recomputing = False
        self._clear()
