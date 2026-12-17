"""Alpha-one transfer of C's existing scoring feature into detached query content."""

import torch
from torch import nn
from torch.nn import functional as F


class CScoreContentTransfer:
    """Inference counterfactual only; no parameters, sampling, or score changes."""
    def __init__(self, model):
        self.frontend = model.frontend
        if self.frontend.content_head is not None:
            raise ValueError('C score-content transfer requires the native content interface without a content_head')
        self.enabled = False
        self._handles = []
        self._clear()

    def _clear(self):
        self.pool = self.original_output = self.output = None
        self.original_content = self.new_content = self.last_stats = None

    def _prepare(self, _module, _args):
        self._clear()

    def _transfer(self, _module, args, output):
        pool, score_head = output['pool'], args[5]
        if not isinstance(score_head, nn.Linear):
            raise ValueError('Expected the shared native linear encoder classification head')
        selected = pool['selected_local']
        indices = selected[..., None].expand(-1, -1, pool['memory'].shape[-1])
        self.pool = pool
        self.original_output = self.output = output
        self.original_content = self.new_content = output['content']
        with torch.no_grad():
            memory = pool['memory'].gather(1, indices)
            if not torch.equal(output['content'], memory.detach()):
                raise RuntimeError('Original content differs from selected native encoder memory')
            if output['content'].requires_grad or output['boxes_unact'].requires_grad:
                raise RuntimeError('Original query content and references must remain detached')
            features = pool['memory'] + pool['boundary_delta']
            feature_logits = F.linear(features, score_head.weight, score_head.bias)
            error = float((feature_logits - pool['logits']).abs().max())
            if (not bool(torch.isfinite(feature_logits).all())
                    or not torch.allclose(feature_logits, pool['logits'], atol=1e-5, rtol=1e-5)):
                raise RuntimeError(f'Shared score-head feature identity failed: max_abs_error={error}')
            delta = pool['boundary_delta'].gather(1, indices).flatten(1)
            flat_memory = memory.flatten(1)
            ratio = delta.norm(dim=1)/flat_memory.norm(dim=1).clamp_min(1e-12)
            cosine = F.cosine_similarity(delta, flat_memory, dim=1)
            content_cosine = F.cosine_similarity(flat_memory, flat_memory + delta, dim=1)
            if not bool(torch.isfinite(ratio).all() & torch.isfinite(cosine).all()
                        & torch.isfinite(content_cosine).all()):
                raise RuntimeError('Selected C residual norm/cosine statistics are nonfinite')
            self.last_stats = dict(
                selected_delta_memory_l2_ratio=ratio.detach().cpu(),
                selected_delta_memory_cosine=cosine.detach().cpu(),
                selected_original_transferred_content_cosine=content_cosine.detach().cpu(),
                score_feature_max_abs_error=error,
            )
            if not self.enabled:
                return None
            self.new_content = features.gather(1, indices).detach()
        self.output = dict(output, content=self.new_content)
        return self.output

    def __enter__(self):
        if self._handles:
            raise RuntimeError('C score-content transfer context is already active')
        self._clear()
        self._handles = [self.frontend.register_forward_pre_hook(self._prepare),
                         self.frontend.register_forward_hook(self._transfer, prepend=True)]
        return self

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._clear()

    def __exit__(self, *_):
        self.close()
