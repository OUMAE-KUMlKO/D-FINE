"""Training-only local selection bridge through the original C scoring MLP."""
import torch

from tools.c_qualified_missed_ranking import CScoreMLP
from tools.c_selection_gradient_probe import plan_cutoff_probe
from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext


@torch.no_grad()
def plan_local_cutoff_probe(pool):
    """Keep only strictly intersecting pairs from the fixed GT-free probe rule."""
    _, candidates = plan_cutoff_probe(pool)
    keep = candidates['pair_iou'] > 0
    pairs = {key: value[keep] for key, value in candidates.items()}
    override = pool['selected_local'].detach().clone()
    override[pairs['batch_indices'], pairs['probe_slots']] = pairs['in_pool_indices']
    return override, pairs


class LocalSelectionGradientContext(QualifiedSwapContext):
    """Recompute live C scores with an external scorer and preserve hard outputs.

    The scorer references the original CScoreMLP modules, optionally wrapped by
    DDP, and must not be registered back onto the detector. The original C
    forward graph is detached from all task paths; only shadow scores train C.
    """
    def __init__(self, model, scorer, enabled=True):
        super().__init__(model)
        self.scorer = scorer
        self.enabled = bool(enabled)

    def _clear(self):
        super()._clear()
        self._inside = False
        self._classifier_weight = None
        self.live_logits = self.zero = self.alpha = self.score_pairs = None
        self.pairs = self.selected_override = None
        self.branch_alphas = self.directions = {}
        self.shadow_max_abs_error = None

    def _prepare(self, _module, args):
        self._clear()
        self._classifier_weight = args[5].weight.detach()
        self._inside = True

    def _capture(self, _module, args):
        if self._inside:
            self.raw_evidence = args[0].detach()

    def inputs(self):
        if self.original_pool is None or self.raw_evidence is None:
            raise RuntimeError('Run a fresh actual frontend forward before reading C scorer inputs')
        return self.raw_evidence, self.original_pool['base_logits'], self._classifier_weight

    def _regather(self, _module, _args, output):
        self._inside = False  # The shadow boundary_encoder must not overwrite actual evidence.
        self.original_output = output
        self.original_pool = {
            key: value.detach() if torch.is_tensor(value) else value
            for key, value in output['pool'].items()}
        self.live_logits = self.scorer(*self.inputs())
        difference = (self.live_logits.detach()-self.original_pool['logits']).abs()
        self.shadow_max_abs_error = float(difference.max())
        if not bool(torch.isfinite(difference).all()) or self.shadow_max_abs_error > 1e-6:
            raise RuntimeError(f'Shadow C scoring changed actual logits: {self.shadow_max_abs_error}')
        self.zero = self.live_logits.sum()*0
        self.selected_override, self.pairs = plan_local_cutoff_probe(self.original_pool)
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
                raise RuntimeError(f'Original {name} must equal its native selected candidate gather')

        # Both the control and empty-pair case retain an explicit zero path to
        # every shadow-scoring parameter without using the actual frontend graph.
        mixed = {name: value+self.zero for name, value in base.items()}
        if self.enabled and self.pairs['batch_indices'].numel():
            alternative = dict(content=gather(self.original_pool['memory'], self.selected_override),
                reference=gather(self.original_pool['coarse_unact'], self.selected_override),
                evidence=evidence(self.selected_override))
            batch, slot = self.pairs['batch_indices'], self.pairs['probe_slots']
            scores = self.live_logits.amax(-1)
            self.score_pairs = torch.stack((scores[batch, self.pairs['out_pool_indices']],
                                           scores[batch, self.pairs['in_pool_indices']]), -1)
            probability = torch.sigmoid(self.score_pairs[:, 1]-self.score_pairs[:, 0])
            self.alpha = probability-probability.detach()
            self.branch_alphas = {name: self.alpha.clone() for name in base}
            self.directions = {name: (alternative[name][batch, slot]-value[batch, slot]).detach()
                               for name, value in base.items()}
            for name, value in base.items():
                coefficient = self.branch_alphas[name].reshape(-1, *([1]*(value.ndim-2)))
                mixed[name][batch, slot] = mixed[name][batch, slot]+coefficient*self.directions[name]
        self.pool = dict(self.original_pool, selected_boundary_evidence=mixed['evidence'])
        self.output = dict(output, pool=self.pool, content=mixed['content'], boxes_unact=mixed['reference'])
        return self.output
