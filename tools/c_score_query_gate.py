"""Experimental candidate-conditioned gate confined to C's scoring branch."""

import torch
from torch import nn


class CScoreQueryGate(nn.Module):
    def __init__(self, hidden_dim, evidence_dim):
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.projection = nn.Linear(hidden_dim, evidence_dim)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, pool_memory):
        return 2 * self.projection(self.query_norm(pool_memory.detach())).sigmoid()


def _frontend(model_or_frontend):
    return getattr(model_or_frontend, 'frontend', model_or_frontend)


def install_score_query_gate(model_or_frontend):
    """Register the zero-initialized head before building DDP or an optimizer."""
    front = _frontend(model_or_frontend)
    if not front.use_boundary_score or front.query_gate is not None:
        raise ValueError('Requires C scoring with the upstream evidence gate disabled')
    if not hasattr(front, 'score_query_gate'):
        # Installation does not advance the paired experiment's random stream.
        with torch.random.fork_rng(devices=[]):
            head = CScoreQueryGate(front.hidden_dim, front.evidence_dim)
        reference = front.delta_projection.weight
        front.score_query_gate = head.to(device=reference.device, dtype=reference.dtype)
    return front.score_query_gate


class CScoreQueryGateContext:
    """Gate fused score evidence while preserving the original Q evidence.

    Enter only after any model deepcopy. ``enabled`` may change between
    forwards. ``last_stats`` holds detached device scalars, avoiding GPU syncs.
    Exiting restores the forward path but retains the registered head.
    """

    def __init__(self, model_or_frontend, enabled=True):
        self.frontend = _frontend(model_or_frontend)
        self.enabled = bool(enabled)
        self.last_stats = {}
        self.calls = 0
        self._pool_memory = None
        self._handle = None

    def __enter__(self):
        front = self.frontend
        if self._handle is not None:
            raise RuntimeError('The gate context is already active')
        if not hasattr(front, 'score_query_gate'):
            raise RuntimeError('Install the score query gate before entering the context')
        self._had_override = '_structured_boundary_evidence' in vars(front)
        self._previous = vars(front).get('_structured_boundary_evidence')
        original = front._structured_boundary_evidence

        def capture(*args, **kwargs):
            self._pool_memory = None
            result = original(*args, **kwargs)
            if self.enabled:
                memory = kwargs.get('pool_memory', args[3] if len(args) > 3 else None)
                if memory is None:
                    raise RuntimeError('The C score gate requires the existing candidate memory')
                self._pool_memory = memory.detach()
            return result

        front._structured_boundary_evidence = capture
        self._handle = front.delta_projection.register_forward_pre_hook(self._gate)
        return self

    def _gate(self, module, inputs):
        self.calls += 1
        memory, self._pool_memory = self._pool_memory, None
        values = inputs[0]
        if not self.enabled:
            zero = values.detach().new_zeros(())
            self.last_stats = dict(enabled=False, mean_gate=zero + 1,
                                   mean_abs_change=zero, max_abs_change=zero)
            return None
        if memory is None:
            raise RuntimeError('No candidate memory was captured for this scoring call')
        gate = self.frontend.score_query_gate(memory).to(values.dtype)
        detached = gate.detach()
        change = (detached - 1).abs()
        self.last_stats = dict(enabled=True, mean_gate=detached.mean(),
                               mean_abs_change=change.mean(), max_abs_change=change.max())
        return (values * gate, *inputs[1:])

    def report(self):
        return dict(calls=self.calls, **self.last_stats)

    def __exit__(self, exc_type, exc_value, traceback):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
            if self._had_override:
                self.frontend._structured_boundary_evidence = self._previous
            else:
                del self.frontend._structured_boundary_evidence
        self._pool_memory = None
        return False
