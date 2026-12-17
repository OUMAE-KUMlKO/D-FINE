"""Inference-only replay of one learned head with global or local actions."""
import torch

from tools.c_independent_selection_gradient import plan_independent_local_probe
from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext


class LocalActionReplayContext(QualifiedSwapContext):
    """Local actions replace one full candidate tuple, without feature mixing.

    Local mode first forces the native C Top300, then uses the actual learned
    score comparison only for its cutoff pair. Original and global modes keep
    their native frontend results. The head runs at most once per forward.
    """
    def __init__(self, model, mode='original'):
        super().__init__(model)
        self.head = getattr(self.frontend, 'quality_rank_head', None)
        if self.head is None or getattr(self.head, 'class_aware', False):
            raise ValueError('Expected an installed scalar selection head')
        self.mode = mode
        self._previous_enabled = None

    def _clear(self):
        super()._clear()
        self.learned_scores = self.base_scores = None
        self.source_selected = self.source_selected_ids = self.global_selected = None
        self.actual_selected = self.actual_selected_ids = None
        self.pairs = self.accepted = self.selected_override = None
        self.retained_count = None
        self.retained_tuple_exact = False

    def _prepare(self, module, args):
        super()._prepare(module, args)
        if self.mode not in ('original', 'global', 'local'):
            raise ValueError(f'Unknown replay mode: {self.mode}')
        self.head.enabled = self.mode != 'original'

    def _capture_scores(self, _module, args, output):
        self.base_scores = args[0].detach()
        self.learned_scores = output.detach()
        if self.mode == 'local':
            return args[0]
        return None

    def _regather(self, module, args, output):
        pool = output['pool']
        native_scores = pool['logits'].detach().amax(-1)
        count = pool['selected_local'].shape[1]
        if self.base_scores is not None and not torch.equal(self.base_scores, native_scores):
            raise RuntimeError('Replay requires the original C-max scores as head input')
        self.base_scores = native_scores
        self.source_selected = native_scores.argsort(dim=1, descending=True, stable=True)[:, :count]
        self.source_selected_ids = pool['ids'].gather(1, self.source_selected)
        if self.learned_scores is not None:
            self.global_selected = self.learned_scores.argsort(dim=1, descending=True, stable=True)[:, :count]
        self.selected_override = None
        if self.mode == 'local':
            if self.learned_scores is None or not torch.equal(pool['selection_scores'], native_scores):
                raise RuntimeError('Local replay must retain learned scores while selecting native C first')
            _, self.pairs = plan_independent_local_probe(pool)
            batch, slot = self.pairs['batch_indices'], self.pairs['probe_slots']
            incoming, outgoing = self.pairs['in_pool_indices'], self.pairs['out_pool_indices']
            self.accepted = self.learned_scores[batch, incoming] > self.learned_scores[batch, outgoing]
            self.selected_override = pool['selected_local'].detach().clone()
            self.selected_override[batch[self.accepted], slot[self.accepted]] = incoming[self.accepted]
        result = super()._regather(module, args, output)
        self.actual_selected = self.pool['selected_local'].detach()
        self.actual_selected_ids = self.pool['ids'].gather(1, self.actual_selected)
        self.retained_count = (self.actual_selected == self.original_pool['selected_local']).sum(-1)
        self.retained_tuple_exact = True  # The base context checked each retained tuple when regathering.
        if self.mode == 'global' and not torch.equal(self.actual_selected, self.global_selected):
            raise RuntimeError('Global replay changed the installed head selection')
        if self.mode == 'original' and not torch.equal(self.actual_selected, self.source_selected):
            raise RuntimeError('Original replay changed native C selection')
        if self.mode == 'local' and not bool((self.retained_count >= count-1).all()):
            raise RuntimeError('Local replay may replace at most one native candidate per image')
        return result

    def __enter__(self):
        self._previous_enabled = self.head.enabled
        super().__enter__()
        self._handles.append(self.head.register_forward_hook(self._capture_scores))
        return self

    def __exit__(self, *args):
        self.head.enabled = self._previous_enabled
        super().__exit__(*args)
