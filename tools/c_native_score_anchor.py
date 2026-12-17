"""Anchor C's original scores using the encoder pool's existing VFL matching.

The context must cover both the detector forward and its criterion call. It
adds no model state and preserves inference; only encoder VFL is mixed. The
criterion pre-hook identifies the encoder logits after AMP-to-FP32 conversion.
"""
import math


class CNativeScoreAnchor:
    def __init__(self, model, criterion, weight=.5):
        if not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError('The base-score loss weight must lie in [0, 1]')
        if not model.frontend.use_boundary_score or 'vfl' not in criterion.losses:
            raise ValueError('Expected C scoring and the original VFL criterion')
        self.model, self.criterion, self.weight = model, criterion, float(weight)
        self.last_stats = {}
        self.criterion_calls = self.encoder_calls = 0
        self._handles = []
        self._active = False
        self._clear()

    def _clear(self):
        self._base_logits = self._encoder_logits = None
        self._in_criterion = False
        self._calls = 0

    def _capture(self, _module, _inputs, output):
        if self._in_criterion:
            raise RuntimeError('A frontend forward cannot overlap a criterion call')
        self._base_logits = output['pool']['base_logits']

    def _prepare(self, _module, args, kwargs):
        self._in_criterion = True
        self._calls = 0
        self.last_stats = {}
        if self._base_logits is None:
            raise RuntimeError('Run a fresh frontend forward before every anchored criterion call')
        outputs = args[0] if args else kwargs['outputs']
        encoder = outputs.get('enc_aux_outputs', [])
        if len(encoder) != 1 or outputs.get('enc_meta', {}).get('class_agnostic', False):
            raise ValueError('Expected exactly one class-aware encoder candidate-pool output')
        self._encoder_logits = encoder[0]['pred_logits']
        if self._encoder_logits.shape != self._base_logits.shape:
            raise ValueError('Base scores and encoder candidate-pool logits must share order and shape')

    def _loss(self, outputs, targets, indices, num_boxes, values=None):
        corrected = self._original_loss(outputs, targets, indices, num_boxes, values=values)
        if outputs['pred_logits'] is not self._encoder_logits:
            return corrected
        self._calls += 1
        if self._calls != 1:
            raise RuntimeError('Encoder candidate-pool VFL must be evaluated exactly once')
        base_outputs = dict(outputs, pred_logits=self._base_logits.float())
        # Identical boxes, indices, normalizer and optional IoU values; no matcher call.
        base = self._original_loss(base_outputs, targets, indices, num_boxes, values=values)
        mixed = (corrected['loss_vfl'] if self.weight == 0 else
                 (1-self.weight) * corrected['loss_vfl'] + self.weight * base['loss_vfl'])
        self.last_stats = dict(weight=self.weight, encoder_calls=self._calls,
            base_vfl=float(base['loss_vfl'].detach()), corrected_vfl=float(corrected['loss_vfl'].detach()),
            mixed_vfl=float(mixed.detach()))
        # Control returns the original result object, with no arithmetic change to its graph.
        return corrected if self.weight == 0 else dict(corrected, loss_vfl=mixed)

    def _finish(self, _module, _args, _kwargs, output):
        calls = self._calls
        self._clear()
        if output is not None:
            if calls != 1:
                raise RuntimeError(f'Expected one encoder VFL call, found {calls}')
            self.criterion_calls += 1
            self.encoder_calls += calls

    def report(self):
        return dict(weight=self.weight, criterion_calls=self.criterion_calls,
                    encoder_calls=self.encoder_calls, last_stats=dict(self.last_stats))

    def __enter__(self):
        if self._active:
            raise RuntimeError('Do not enter the same C anchoring context twice')
        self._active = True
        self._had_override = 'loss_labels_vfl' in vars(self.criterion)
        self._previous_override = vars(self.criterion).get('loss_labels_vfl')
        self._original_loss = self.criterion.loss_labels_vfl
        try:
            self.criterion.loss_labels_vfl = self._loss
            self._handles.append(self.model.frontend.register_forward_hook(self._capture))
            self._handles.append(self.criterion.register_forward_pre_hook(self._prepare, with_kwargs=True))
            self._handles.append(self.criterion.register_forward_hook(
                self._finish, with_kwargs=True, always_call=True))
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
        self._active = False
        self._clear()
