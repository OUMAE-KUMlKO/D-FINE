"""Remove per-image, predicted-C-class residual offsets without retraining."""
import torch

from tools.c_local_action_replay import LocalActionReplayContext
from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext


def center_class_residual(base_scores, learned_scores, classes, num_classes):
    """Keep the native C score; center only the extra head's residual."""
    residual = learned_scores.double() - base_scores.double()
    counts = torch.zeros((classes.shape[0], num_classes), device=classes.device,
                         dtype=torch.long).scatter_add_(1, classes, torch.ones_like(classes))
    sums = torch.zeros_like(counts, dtype=torch.float64).scatter_add_(1, classes, residual)
    means = sums / counts.clamp_min(1)
    centered = learned_scores - means.gather(1, classes).to(learned_scores.dtype)
    # Differences within one class are unchanged algebraically. Report the
    # largest possible pair-gap error caused by finite-precision subtraction.
    changes = centered.double() - learned_scores.double()
    high = torch.full_like(means, -torch.inf).scatter_reduce_(1, classes, changes, reduce='amax')
    low = torch.full_like(means, torch.inf).scatter_reduce_(1, classes, changes, reduce='amin')
    gap_error = torch.where(counts > 0, high-low, 0).amax(-1)
    return centered, means, counts, gap_error


class ClassCenterReplayContext(LocalActionReplayContext):
    def _clear(self):
        super()._clear()
        self.classes = self.centered_scores = self.class_means = None
        self.class_counts = self.gap_error = None

    def _prepare(self, _module, _args):
        self._clear()
        if self.mode not in ('original', 'global', 'centered'):
            raise ValueError(f'Unknown class-centering mode: {self.mode}')
        self.head.enabled = self.mode != 'original'

    def _regather(self, module, args, output):
        pool = output['pool']
        self.base_scores = pool['logits'].detach().amax(-1)
        self.classes = pool['logits'].detach().argmax(-1)
        count = pool['selected_local'].shape[1]
        self.source_selected = self.base_scores.argsort(dim=1, descending=True, stable=True)[:, :count]
        self.source_selected_ids = pool['ids'].gather(1, self.source_selected)
        self.class_counts = torch.zeros_like(pool['logits'][:, 0], dtype=torch.long).scatter_add_(
            1, self.classes, torch.ones_like(self.classes))
        if self.learned_scores is not None:
            if not torch.equal(self.learned_scores, pool['selection_scores']):
                raise RuntimeError('Expected the installed head native selection scores')
            self.global_selected = self.learned_scores.argsort(dim=1, descending=True, stable=True)[:, :count]
            self.centered_scores, self.class_means, self.class_counts, self.gap_error = center_class_residual(
                self.base_scores, self.learned_scores, self.classes, pool['logits'].shape[-1])
            if not bool(torch.isfinite(self.centered_scores).all()) or bool((self.gap_error > 1e-5).any()):
                raise RuntimeError('Centering produced invalid scores or changed within-class gaps')
        self.selected_override = None
        if self.mode == 'centered':
            self.selected_override = self.centered_scores.argsort(dim=1, descending=True, stable=True)[:, :count]
        result = QualifiedSwapContext._regather(self, module, args, output)
        if self.mode == 'centered':
            self.pool['selection_scores'] = self.centered_scores
        self.actual_selected = self.pool['selected_local'].detach()
        self.actual_selected_ids = self.pool['ids'].gather(1, self.actual_selected)
        self.retained_count = (self.actual_selected == self.original_pool['selected_local']).sum(-1)
        self.retained_tuple_exact = True
        expected = self.source_selected if self.mode == 'original' else self.global_selected
        if self.mode != 'centered' and not torch.equal(self.actual_selected, expected):
            raise RuntimeError('Unmodified original/global selection changed')
        return result
