"""Temporary inference-only gate floor for the incremental Ws content."""
from contextlib import contextmanager
import math

from torch.nn import functional as F

from src.zoo.dfine.boundary_score import QueryConditionedContentHead


@contextmanager
def spatial_gate_floor(model, tau):
    """Yield audit counters while flooring only the Ws activation difference.

    Call with the fixed model in eval mode under no_grad. The original content
    output is augmented by W_out((max(g, tau) - g) * (h_on - GELU(base))),
    without output bias. Actual forward outputs supply base, h_on and g, so
    nesting with ``disabled_branch(model, 'spatial')`` in either order leaves
    the Ws-OFF output unchanged. Parameters and forward methods are untouched.
    """
    tau = float(tau)
    if not math.isfinite(tau) or not 0 <= tau <= 2:
        raise ValueError('Spatial gate floor must be finite and in [0, 2]')
    frontend = model.frontend
    head = frontend.content_head
    if (getattr(frontend, 'content_spatial_mode', None) != 'centered'
            or not frontend.content_enabled
            or not isinstance(head, QueryConditionedContentHead)
            or head.spatial_projection is None):
        raise ValueError('Spatial gate floor requires centered conditioned content with enabled Ws')

    audit = dict(tau=tau, calls=0, nonzero_correction_calls=0, max_correction_abs=0.)
    captured = {}
    handles = []

    def capture_base(_module, _inputs, output):
        captured['base'] = output

    def capture_activation(_module, _inputs, output):
        captured['activation'] = output

    def capture_gate(_module, _inputs, output):
        # Match the head's native dtype/device and operation order exactly.
        captured['gate'] = 2 * output.sigmoid()

    def add_correction(_module, _inputs, output):
        audit['calls'] += 1
        if tau == 0:
            return output
        base = captured.pop('base')
        activation = captured.pop('activation')
        gate = captured.pop('gate')
        delta = activation - F.gelu(base, approximate=head.activation.approximate)
        correction = F.linear((gate.clamp_min(tau) - gate) * delta,
                              head.output_projection.weight, bias=None)
        maximum = correction.abs().max().item()
        audit['max_correction_abs'] = max(audit['max_correction_abs'], maximum)
        if maximum == 0:
            return output
        audit['nonzero_correction_calls'] += 1
        return output + correction

    try:
        if tau != 0:
            handles.append(head.input_projection.register_forward_hook(capture_base))
            handles.append(head.activation.register_forward_hook(capture_activation))
            handles.append(head.query_gate.register_forward_hook(capture_gate))
        handles.append(head.register_forward_hook(add_correction))
        yield audit
    finally:
        for handle in handles:
            handle.remove()
        captured.clear()
