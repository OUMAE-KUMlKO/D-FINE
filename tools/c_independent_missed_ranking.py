"""Independent scalar selection residual with original-C qualified targets."""

import torch

from tools.c_quality_rank_head import install_quality_rank_head
from tools.c_qualified_missed_ranking import build_qualified_missed_pairs, _final_coverage


def install_independent_missed_head(model_or_frontend):
    """Reuse the existing9281-parameter joint head and native frontend entry."""
    return install_quality_rank_head(model_or_frontend, mode='joint_mlp')


def independent_proxy_logits(original_logits, live_scores):
    """Training proxy only; never replace the actual frontend pool logits."""
    original = original_logits.detach().float()
    residual = live_scores.float() - original.amax(-1)
    return original + residual[..., None]


@torch.no_grad()
def build_independent_missed_pairs(pool, outputs, targets, indices):
    # Original C logits determine GT class correctness and all qualifications.
    # Only the chosen negative changes to reflect the real selection scores.
    pairs = build_qualified_missed_pairs(pool, outputs, targets, indices)
    for batch, target in enumerate(targets):
        pair_mask = pairs['batch_indices'] == batch
        if not bool(pair_mask.any()):
            continue
        selected = pool['selected_local'][batch].detach()
        source = indices[batch][0].detach().to(selected.device)
        matched = torch.zeros(pool['logits'].shape[1], dtype=torch.bool, device=selected.device)
        matched[source] = True
        _, contributors = _final_coverage(outputs['pred_boxes'][batch].detach(),
            outputs['pred_logits'][batch].detach(), target['boxes'].detach(), target['labels'].detach())
        negatives = selected[~matched[selected] & ~contributors]
        if not negatives.numel():
            raise RuntimeError('Original qualified pairs require at least one legal selected negative')
        scores = pool['selection_scores'][batch].detach()[negatives]
        pairs['neg_pool_indices'][pair_mask] = negatives[scores.argmin()]
    return pairs


class IndependentMissedCapture:
    """Observe existing C evidence and pool, without adding a model path."""
    def __init__(self, model):
        self.frontend = model.frontend
        self._handles = []
        self._clear()

    def _clear(self):
        self._inside = False
        self.raw_evidence = self.fused_evidence = self.pool = None

    def _prepare(self, _module, _args):
        self._clear()
        self._inside = True

    def _capture_raw(self, _module, args):
        if self._inside:
            self.raw_evidence = args[0].detach()

    def _capture_fused(self, _module, _args, output):
        if self._inside:
            self.fused_evidence = output.detach()

    def _capture_pool(self, _module, _args, output):
        self.pool = {key: value.detach() if isinstance(value, torch.Tensor) else value
                     for key, value in output['pool'].items()}
        self._inside = False

    def inputs(self):
        if self.pool is None or self.fused_evidence is None:
            raise RuntimeError('Run a fresh actual frontend forward before independent ranking')
        return self.pool['logits'].amax(-1), self.fused_evidence, self.pool['memory']

    def __enter__(self):
        if self._handles:
            raise RuntimeError('Independent ranking capture is already active')
        self._clear()
        self._handles = [self.frontend.register_forward_pre_hook(self._prepare),
                         self.frontend.boundary_encoder.register_forward_pre_hook(self._capture_raw),
                         self.frontend.fusion.register_forward_hook(self._capture_fused),
                         self.frontend.register_forward_hook(self._capture_pool)]
        return self

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._clear()

    def __exit__(self, *_):
        self.close()
