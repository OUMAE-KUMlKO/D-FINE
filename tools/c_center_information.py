"""One additional point from C's already projected feature map for candidate ranking."""
import torch
from torch import nn
from torch.nn import functional as F

from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext


def sample_projected_centers(projected, centers):
    sampled = F.grid_sample(projected.detach(), centers.detach().unsqueeze(2)*2-1,
                            mode='bilinear', padding_mode='zeros', align_corners=False)
    return sampled.squeeze(-1).transpose(1, 2).contiguous()


class CenterInformationHead(nn.Module):
    mode = 'center_information'

    def __init__(self, evidence_dim=32, hidden_dim=256):
        super().__init__()
        self.memory_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.point_norm = nn.LayerNorm(evidence_dim, elementwise_affine=False)
        self.projection = nn.Sequential(nn.Linear(hidden_dim+2*evidence_dim, 32),
                                        nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)
        self.enabled = True

    def forward(self, base_scores, evidence, memory, point_features):
        with torch.autocast(device_type=evidence.device.type, enabled=False):
            inputs = torch.cat((evidence.detach().float(), self.memory_norm(memory.detach().float()),
                                self.point_norm(point_features.detach().float())), -1)
            return base_scores.detach().float()+self.projection(inputs).squeeze(-1)


def install_center_information_head(model):
    frontend = model.frontend
    if any(getattr(frontend, name, None) is not None for name in
           ('quality_rank_head', 'neighbor_rank_head', 'center_rank_head')):
        raise ValueError('Do not combine this probe with another candidate-ranking head')
    frontend.center_rank_head = CenterInformationHead(frontend.evidence_dim, frontend.hidden_dim).to(
        device=frontend.delta_projection.weight.device, dtype=torch.float32)
    return frontend.center_rank_head


class CenterInformationContext(QualifiedSwapContext):
    def __init__(self, model, mode='center'):
        self.mode = mode
        super().__init__(model)
        self.head = self.frontend.center_rank_head

    def _clear(self):
        super()._clear()
        self.anchors_unact = self.projected = self.fused_evidence = self.point_features = None
        self.source_selected = self.actual_scores = self.sample_centers = self._inputs = None
        self.original_projection_calls = self.extra_grid_sample_calls = 0
        self.pool_candidates = self.point_samples = 0
        self.anchor_to_coarse_distance_sum = self.point_feature_l2_sum = 0.
        self.selected_override = None

    def _prepare(self, module, args):
        super()._prepare(module, args)
        self.anchors_unact = args[2].detach()

    def _capture_projected(self, _module, _args, output):
        self.projected = output.detach()
        self.original_projection_calls += 1

    def _capture_fused(self, _module, _args, output):
        self.fused_evidence = output.detach()

    def _regather(self, module, args, output):
        if self.mode not in ('anchor', 'center'):
            raise ValueError(f'Unknown point sampling mode: {self.mode}')
        pool = output['pool']
        scores = pool['logits'].detach().amax(-1)
        if not torch.equal(scores, pool['selection_scores']) or self.original_projection_calls != 1:
            raise RuntimeError('Require original C scoring and exactly one original C projection')
        self.pool_candidates = scores.numel()
        self.source_selected = pool['selected_local'].detach()
        anchors = self.anchors_unact.expand(scores.shape[0], -1, -1).gather(
            1, pool['ids'][..., None].expand(-1, -1, 4))
        if not bool(torch.isfinite(anchors).all()):
            raise RuntimeError('Selected pool anchors must be valid encoder anchors')
        anchor_centers = anchors.sigmoid()[..., :2]
        coarse_centers = pool['boxes'].detach()[..., :2]
        height, width = self.projected.shape[-2:]
        pixel_size = coarse_centers.new_tensor([width, height])*self.frontend.feature_stride
        self.anchor_to_coarse_distance_sum = float(((coarse_centers-anchor_centers)*pixel_size).norm(dim=-1).sum())
        self.actual_scores = scores
        if self.head.enabled:
            self.sample_centers = anchor_centers if self.mode == 'anchor' else coarse_centers
            self.point_features = sample_projected_centers(self.projected, self.sample_centers)
            self.point_samples = self.pool_candidates
            self.extra_grid_sample_calls = 1
            self.point_feature_l2_sum = float(self.point_features.norm(dim=-1).sum())
            self._inputs = (scores, self.fused_evidence, pool['memory'].detach(), self.point_features)
            with torch.no_grad():
                self.actual_scores = self.head(*self._inputs)
            self.selected_override = self.actual_scores.argsort(dim=1, descending=True, stable=True)[:, :self.source_selected.shape[1]]
        result = super()._regather(module, args, output)
        if self.head.enabled:
            self.pool['selection_scores'] = self.actual_scores.detach()
        return result

    def inputs(self):
        if self._inputs is None:
            raise RuntimeError('Run a head-enabled detector pass before requesting sampled scoring inputs')
        return self._inputs

    def statistics(self):
        return {name:getattr(self, name) for name in ('pool_candidates', 'point_samples',
            'original_projection_calls', 'extra_grid_sample_calls',
            'anchor_to_coarse_distance_sum', 'point_feature_l2_sum')}

    def __enter__(self):
        super().__enter__()
        self._handles.extend((self.frontend.projection.register_forward_hook(self._capture_projected),
                              self.frontend.fusion.register_forward_hook(self._capture_fused)))
        return self
