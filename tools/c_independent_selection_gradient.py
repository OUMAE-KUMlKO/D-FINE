"""Task-gradient bridge for an independent C selection residual only."""
import torch

from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy, box_iou
from tools.c_quality_rank_head import install_quality_rank_head
from tools.c_independent_missed_ranking import IndependentMissedCapture, independent_proxy_logits


def install_independent_selection_head(model_or_frontend):
    return install_quality_rank_head(model_or_frontend, mode='joint_mlp')


@torch.no_grad()
def plan_independent_local_probe(pool):
    """Use actual ranking, original C classes, and strictly intersecting pairs."""
    scores = pool['selection_scores'].detach()
    selected = pool['selected_local'].detach()
    order = scores.argsort(dim=1, descending=True, stable=True)
    count = selected.shape[1]
    if not torch.equal(selected, order[:, :count]):
        raise ValueError('Selected candidates must follow the actual selection-score Top300 order')
    labels = pool['logits'].detach().argmax(-1)
    override = selected.clone()
    records = []
    for batch in range(len(selected)):
        outgoing = selected[batch, -1]
        candidates = order[batch, count:]
        candidates = candidates[labels[batch, candidates] == labels[batch, outgoing]]
        if not candidates.numel():
            continue
        overlaps = box_iou(box_cxcywh_to_xyxy(pool['boxes'][batch, outgoing][None]),
                          box_cxcywh_to_xyxy(pool['boxes'][batch, candidates]))[0][0]
        best = overlaps.argmax()
        if not bool(overlaps[best] > 0):
            continue
        incoming = candidates[best]
        override[batch, -1] = incoming
        records.append((batch, count-1, outgoing, incoming, overlaps[best]))
    names = ('batch_indices', 'probe_slots', 'out_pool_indices', 'in_pool_indices')
    pairs = {name: selected.new_tensor([int(row[index]) for row in records])
             for index, name in enumerate(names)}
    pairs['pair_iou'] = torch.stack([row[4] for row in records]) if records else scores.new_empty(0)
    return override, pairs


class IndependentSelectionGradientContext(IndependentMissedCapture):
    """Keep native C fixed and connect only external shadow-head scores to tasks.

    The actual installed head still chooses the hard Top300. Its original
    forward graph is not used for training; scorer must wrap that same head.
    Control/no-pair tuples retain a zero graph to all head parameters.
    """
    def __init__(self, model, scorer, enabled=True):
        super().__init__(model)
        front = self.frontend
        if (front.content_head is not None or front.content_attention or front.export_boundary_spatial
                or not front.export_boundary_evidence or not front.use_boundary_score):
            raise ValueError('Requires native content and mean boundary-evidence export')
        head = getattr(front, 'quality_rank_head', None)
        if head is None or head.mode != 'joint_mlp' or getattr(scorer, 'module', scorer) is not head:
            raise ValueError('External scorer must wrap the installed joint_mlp selection head')
        self.scorer, self.enabled = scorer, bool(enabled)

    def _clear(self):
        super()._clear()
        self.original_pool = self.original_output = self.output = None
        self.live_scores = self.proxy_logits = self.zero = self.alpha = self.score_pairs = None
        self.pairs = self.selected_override = None
        self.branch_alphas = self.directions = {}
        self.shadow_max_abs_error = self.proxy_max_abs_error = None

    def _capture_pool(self, module, args, output):
        super()._capture_pool(module, args, output)
        self.original_output = output
        self.original_pool = self.pool
        self.live_scores = self.scorer(*self.inputs())
        self.proxy_logits = independent_proxy_logits(self.original_pool['logits'], self.live_scores)
        shadow_difference = (self.live_scores.detach()-self.original_pool['selection_scores']).abs()
        proxy_difference = (self.proxy_logits.detach().amax(-1)-self.live_scores.detach()).abs()
        self.shadow_max_abs_error = float(shadow_difference.max())
        self.proxy_max_abs_error = float(proxy_difference.max())
        if (not bool(torch.isfinite(shadow_difference).all()) or not bool(torch.isfinite(proxy_difference).all())
                or max(self.shadow_max_abs_error, self.proxy_max_abs_error) > 1e-6):
            raise RuntimeError(f'Independent selection score mismatch: shadow={self.shadow_max_abs_error}, '
                               f'proxy={self.proxy_max_abs_error}')
        self.zero = self.live_scores.sum()*0
        self.selected_override, self.pairs = plan_independent_local_probe(self.original_pool)
        selected = self.original_pool['selected_local']

        def gather(value, indices):
            return value.detach().gather(1, indices[..., None].expand(-1, -1, value.shape[-1]))

        def evidence(indices):
            return gather(self.raw_evidence, indices).reshape(
                *indices.shape, 4, self.frontend.normal, self.frontend.evidence_dim)

        base = dict(content=output['content'].detach(), reference=output['boxes_unact'].detach(),
                    evidence=self.original_pool['selected_boundary_evidence'])
        expected = dict(content=gather(self.original_pool['memory'], selected),
                        reference=gather(self.original_pool['coarse_unact'], selected), evidence=evidence(selected))
        for name in base:
            if not torch.equal(base[name], expected[name]):
                raise RuntimeError(f'Original {name} is not the native selected candidate gather')
        mixed = {name:value+self.zero for name,value in base.items()}
        if self.enabled and self.pairs['batch_indices'].numel():
            alternative = dict(content=gather(self.original_pool['memory'], self.selected_override),
                reference=gather(self.original_pool['coarse_unact'], self.selected_override),
                evidence=evidence(self.selected_override))
            batch, slot = self.pairs['batch_indices'], self.pairs['probe_slots']
            self.score_pairs = torch.stack((self.live_scores[batch, self.pairs['out_pool_indices']],
                                           self.live_scores[batch, self.pairs['in_pool_indices']]), -1)
            probability = torch.sigmoid(self.score_pairs[:, 1]-self.score_pairs[:, 0])
            self.alpha = probability-probability.detach()
            self.branch_alphas = {name:self.alpha.clone() for name in base}
            self.directions = {name:(alternative[name][batch, slot]-value[batch, slot]).detach()
                               for name,value in base.items()}
            for name,value in base.items():
                coefficient = self.branch_alphas[name].reshape(-1, *([1]*(value.ndim-2)))
                mixed[name][batch, slot] = mixed[name][batch, slot]+coefficient*self.directions[name]
        self.pool = dict(self.original_pool, selected_boundary_evidence=mixed['evidence'])
        self.output = dict(output, pool=self.pool, content=mixed['content'], boxes_unact=mixed['reference'])
        return self.output

    def __enter__(self):
        if self._handles:
            raise RuntimeError('Independent selection gradient context is already active')
        self._clear()
        self._handles = [self.frontend.register_forward_pre_hook(self._prepare),
            self.frontend.boundary_encoder.register_forward_pre_hook(self._capture_raw),
            self.frontend.fusion.register_forward_hook(self._capture_fused),
            self.frontend.register_forward_hook(self._capture_pool, prepend=True)]
        return self
