"""Candidate ranking conditioned on existing selected-query features."""
import torch
from torch import nn

from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext


@torch.no_grad()
def nearest_selected_neighbors(boxes, classes, selected):
    reference = boxes.gather(1, selected[..., None].expand(-1, -1, 4))
    reference_classes = classes.gather(1, selected)
    distance = torch.cdist(boxes[..., :2].float(), reference[..., :2].float(),
                           compute_mode='donot_use_mm_for_euclid_dist')
    identity = torch.arange(boxes.shape[1], device=boxes.device)[None, :, None]
    allowed = (classes[..., None] == reference_classes[:, None]) & (identity != selected[:, None])
    distance = distance.masked_fill(~allowed, torch.inf)
    minimum, position = distance.min(-1)
    valid = minimum.isfinite()
    neighbors = selected.gather(1, position)
    return neighbors.masked_fill(~valid, 0), valid


@torch.no_grad()
def shuffle_neighbor_correspondence(neighbors, valid, classes):
    """Within-class cyclic permutation, repairing self-maps without changing counts.

    Every repaired self-map is swapped with a row carrying another identity.
    Such a row exists because the original assignment had no self-map.
    Empty/single-neighbor groups can remain unchanged; report actual changes.
    """
    result = neighbors.clone()
    for batch in range(len(classes)):
        for label in classes[batch, valid[batch]].unique():
            candidates = torch.where(valid[batch] & (classes[batch] == label))[0]
            values = neighbors[batch, candidates].roll(1).clone()
            for index in torch.where(values == candidates)[0].tolist():
                if values[index] != candidates[index]:
                    continue
                alternatives = torch.where(values != candidates[index])[0]
                if not len(alternatives):
                    raise RuntimeError('A valid original neighbor multiset must allow self-map repair')
                other = int(alternatives[0])
                first, second = values[index].clone(), values[other].clone()
                values[index], values[other] = second, first
            if bool((values == candidates).any()):
                raise RuntimeError('Shuffled control must also exclude the candidate itself')
            if not torch.equal(values.sort().values, neighbors[batch, candidates].sort().values):
                raise RuntimeError('Shuffled control changed the per-class neighbor multiset')
            result[batch, candidates] = values
    return result


class NeighborContextHead(nn.Module):
    mode = 'neighbor_context'

    def __init__(self, evidence_dim=32, hidden_dim=256):
        super().__init__()
        self.memory_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.projection = nn.Sequential(nn.Linear(2*(evidence_dim+hidden_dim), 32),
                                        nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)
        self.enabled = True

    def forward(self, base_scores, evidence, memory, neighbors, valid):
        with torch.autocast(device_type=evidence.device.type, enabled=False):
            own = torch.cat((evidence.detach().float(), self.memory_norm(memory.detach().float())), -1)
            other = own.gather(1, neighbors.detach()[..., None].expand_as(own))
            difference = (other-own)*valid.detach()[..., None]
            return base_scores.detach().float() + self.projection(torch.cat((own, difference), -1)).squeeze(-1)


def install_neighbor_context_head(model):
    frontend = model.frontend
    if getattr(frontend, 'quality_rank_head', None) is not None:
        raise ValueError('Do not combine this diagnostic with another learned selection head')
    if hasattr(frontend, 'neighbor_rank_head'):
        raise ValueError('Neighbor head is already installed')
    frontend.neighbor_rank_head = NeighborContextHead(frontend.evidence_dim, frontend.hidden_dim).to(
        device=frontend.delta_projection.weight.device, dtype=torch.float32)
    return frontend.neighbor_rank_head


class NeighborContext(QualifiedSwapContext):
    def __init__(self, model, mode='local'):
        self.mode = mode
        super().__init__(model)
        self.head = self.frontend.neighbor_rank_head

    def _clear(self):
        super()._clear()
        self.fused_evidence = self.actual_scores = self.source_selected = None
        self.original_neighbor_indices = self.neighbor_indices = self.neighbor_valid = None
        self.changed_neighbors = self._inputs = self.selected_override = None
        self.neighbor_distance_sum = self.original_neighbor_distance_sum = None

    def _capture_fused(self, _module, _args, output):
        self.fused_evidence = output.detach()

    def _regather(self, module, args, output):
        if self.mode not in ('local', 'shuffled'):
            raise ValueError(f'Unknown neighbor context: {self.mode}')
        pool = output['pool']
        scores = pool['logits'].detach().amax(-1)
        if not torch.equal(scores, pool['selection_scores']):
            raise RuntimeError('Neighbor context requires unmodified original C scoring')
        self.source_selected = pool['selected_local'].detach()
        classes = pool['logits'].detach().argmax(-1)
        self.original_neighbor_indices, self.neighbor_valid = nearest_selected_neighbors(
            pool['boxes'].detach(), classes, self.source_selected)
        self.neighbor_indices = (shuffle_neighbor_correspondence(self.original_neighbor_indices,
            self.neighbor_valid, classes) if self.mode == 'shuffled' else self.original_neighbor_indices)
        self.changed_neighbors = self.neighbor_valid & (self.neighbor_indices != self.original_neighbor_indices)
        centers = pool['boxes'].detach()[..., :2]
        def distance_sum(indices):
            other = centers.gather(1, indices[..., None].expand(-1, -1, 2))
            return float((other-centers).norm(dim=-1)[self.neighbor_valid].sum())
        self.original_neighbor_distance_sum = distance_sum(self.original_neighbor_indices)
        self.neighbor_distance_sum = distance_sum(self.neighbor_indices)
        self._inputs = (scores, self.fused_evidence, pool['memory'].detach(),
                        self.neighbor_indices, self.neighbor_valid)
        with torch.no_grad():
            self.actual_scores = self.head(*self._inputs) if self.head.enabled else scores
        self.selected_override = (self.actual_scores.argsort(dim=1, descending=True, stable=True)
                                  [:, :self.source_selected.shape[1]]) if self.head.enabled else None
        result = super()._regather(module, args, output)
        if self.head.enabled:
            self.pool['selection_scores'] = self.actual_scores.detach()
        return result

    def inputs(self):
        if self._inputs is None:
            raise RuntimeError('Run the detector before requesting scoring inputs')
        return self._inputs

    def statistics(self):
        identities = torch.arange(self.neighbor_indices.shape[1], device=self.neighbor_indices.device)[None]
        return dict(total_candidates=self.neighbor_valid.numel(), valid_neighbors=int(self.neighbor_valid.sum()),
            changed_neighbors=int(self.changed_neighbors.sum()),
            self_neighbors=int(((self.neighbor_indices == identities)&self.neighbor_valid).sum()),
            neighbor_distance_sum=self.neighbor_distance_sum,
            original_neighbor_distance_sum=self.original_neighbor_distance_sum)

    def __enter__(self):
        super().__enter__()
        self._handles.append(self.frontend.fusion.register_forward_hook(self._capture_fused))
        return self
