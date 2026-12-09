"""Install boundary-conditioned content reconstruction before the first G5.

The registered bridge owns its head and transient cache, but no detector modules.
Bound hooks/core methods therefore follow their own bridge during EMA deepcopy.
"""
import torch
from torch import nn

from tools.query_boundary_content import BoundaryContentReconstruction, CapturingAttentionCore


class BoundaryContentBridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = BoundaryContentReconstruction()
        self.enabled = True
        self._evidence = None
        self._capture = CapturingAttentionCore()
        self.last_stats = {}

    def clear(self):
        self._evidence = None
        self._capture.scale_content = None
        self._capture.scale_mass = None

    def capture_evidence(self, _module, _inputs, output):
        self.clear()
        self._evidence = output['pool']['selected_boundary_evidence'].flatten(2)

    def core(self, value, value_spatial_shapes, sampling_locations,
             attention_weights, num_points_list):
        return self._capture(value, value_spatial_shapes, sampling_locations,
                             attention_weights, num_points_list, method='default')

    def reconstruct(self, _module, _inputs, output):
        evidence, content = self._evidence, self._capture.scale_content
        try:
            if (output.ndim != 3 or output.shape[-1] != 256 or output.shape[1] < 300
                    or evidence is None or evidence.shape != (output.shape[0], 300, 384)
                    or content is None or content.shape != (*output.shape[:2], 3, 256)):
                raise ValueError('Expected live C evidence and first-layer content for 300 ordinary queries')
            dn_queries = output.shape[1] - 300
            ordinary = output[:, dn_queries:]
            if self.enabled:
                updated = self.head(ordinary, content[:, dn_queries:], evidence)
                result = torch.cat((output[:, :dn_queries], updated), dim=1) if dn_queries else updated
            else:
                updated, result = ordinary, output
            with torch.no_grad():
                relative = ((updated.float()-ordinary.float()).norm(dim=-1)
                            / ordinary.float().norm(dim=-1).clamp_min(1e-12)).mean()
                self.last_stats = dict(ordinary_relative_change=relative.detach(),
                    dn_queries=dn_queries,
                    dn_exact=torch.equal(result[:, :dn_queries], output[:, :dn_queries]),
                    evidence_live=evidence.requires_grad, content_live=content.requires_grad,
                    enabled=self.enabled)
            return result
        finally:
            # Activations are retained only by autograd, never by the EMA object.
            self.clear()


def install_boundary_content(model):
    """Register a 75,936-parameter head and return its enabled live bridge.

    Ordinary q1 is replaced after its native Gate/FFN and before native pre-box,
    first G5 and subsequent decoder layers. C, sampling and DN inputs are intact.
    """
    if hasattr(model, 'boundary_content'):
        return model.boundary_content
    layers = model.decoder.decoder.layers
    attention = layers[0].cross_attn
    if (len(layers) != 6 or attention.method != 'default' or attention.embed_dim != 256
            or attention.num_heads != 8 or attention.head_dim != 32
            or list(attention.num_points_list) != [3, 6, 3]):
        raise ValueError('Expected original six-layer G5 with dim256, heads8 and points[3,6,3]')
    bridge = BoundaryContentBridge().to(device=next(model.parameters()).device)
    model.boundary_content = bridge
    model.frontend.register_forward_hook(bridge.capture_evidence)
    attention.ms_deformable_attn_core = bridge.core
    layers[0].register_forward_hook(bridge.reconstruct)
    return bridge
