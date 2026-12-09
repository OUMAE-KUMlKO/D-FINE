"""Small offline probe: C evidence conditions actual first-attention content."""
import torch
from torch import nn
import torch.nn.functional as F


class CapturingAttentionCore:
    """Preserve the retained model's sampling/aggregation and retain each scale.

    The native return uses the same concatenate, multiply, sum and reshape order
    as the frozen D-FINE core. Per-scale sums are additional readouts of those
    already sampled values, before the attention output projection.
    """

    def __init__(self):
        self.scale_content = None
        self.scale_mass = None

    def __call__(self, value, value_spatial_shapes, sampling_locations,
                 attention_weights, num_points_list, method='default'):
        if method != 'default' or list(num_points_list) != [3, 6, 3]:
            raise ValueError('Expected retained three-scale bilinear attention with [3,6,3] points')
        bs, n_head, channels, _ = value[0].shape
        query_count = sampling_locations.shape[1]
        grids = (2 * sampling_locations - 1).permute(0, 2, 1, 3, 4).flatten(0, 1)
        grids_by_level = grids.split(num_points_list, dim=-2)
        sampled = []
        for level, (height, width) in enumerate(value_spatial_shapes):
            value_l = value[level].reshape(bs * n_head, channels, height, width)
            sampled.append(F.grid_sample(value_l, grids_by_level[level],
                mode='bilinear', padding_mode='zeros', align_corners=False))
        weights = attention_weights.permute(0, 2, 1, 3).reshape(
            bs * n_head, 1, query_count, sum(num_points_list))
        weighted = torch.concat(sampled, dim=-1) * weights
        # Do not substitute sum(scale_content): that changes reduction order.
        output = weighted.sum(-1).reshape(bs, n_head * channels, query_count)
        self.scale_content = torch.stack([
            level.sum(-1).reshape(bs, n_head * channels, query_count).permute(0, 2, 1)
            for level in weighted.split(num_points_list, dim=-1)
        ], dim=2)
        self.scale_mass = torch.stack([
            level.sum(-1) for level in attention_weights.split(num_points_list, dim=-1)
        ], dim=-1)
        return output.permute(0, 2, 1)


class BoundaryContentReconstruction(nn.Module):
    """Write transformed image content into q; boundary evidence only conditions it."""

    def __init__(self, qdim=256, edim=384, bottleneck=32):
        super().__init__()
        self.bottleneck = bottleneck
        self.query_norm = nn.LayerNorm(qdim, elementwise_affine=False)
        self.evidence_norm = nn.LayerNorm(edim, elementwise_affine=False)
        self.content_norm = nn.LayerNorm(qdim, elementwise_affine=False)
        self.query_condition = nn.Linear(qdim, bottleneck)
        self.evidence_condition = nn.Linear(edim, bottleneck)
        self.gates = nn.Linear(2 * bottleneck, 3 * bottleneck)
        self.content_in = nn.ModuleList([
            nn.Linear(qdim, bottleneck, bias=False) for _ in range(3)])
        self.content_out = nn.ModuleList([
            nn.Linear(bottleneck, qdim, bias=False) for _ in range(3)])
        for output in self.content_out:
            nn.init.zeros_(output.weight)

    def forward(self, q, u, e):
        condition = torch.cat((
            F.gelu(self.query_condition(self.query_norm(q))),
            F.gelu(self.evidence_condition(self.evidence_norm(e))),
        ), dim=-1)
        gates = self.gates(condition).sigmoid().reshape(*q.shape[:-1], 3, self.bottleneck)
        content = self.content_norm(u)
        delta = sum(self.content_out[level](
            gates[..., level, :] * F.gelu(self.content_in[level](content[..., level, :])))
            for level in range(3))
        return q + delta


def matched_evidence_permutation(boxes, confidence, seed=0):
    """Permute evidence within one image, matching predicted size and confidence.

    Bins use log2(sqrt(normalized box area)) / 0.5 and confidence / 0.1.
    All groups of size >=2 are deranged by a random cyclic permutation. Singleton
    evidence is unchanged and explicitly counted; no GT information is consumed.
    """
    boxes_cpu = boxes.detach().to(device='cpu', dtype=torch.float64)
    scores = confidence.detach().to(device='cpu', dtype=torch.float64)
    sizes = boxes_cpu[:, 2:].clamp_min(1e-12).prod(-1).sqrt().log2()
    size_bins = (sizes / .5).floor().long()
    score_bins = (scores / .1).floor().long()
    groups = {}
    for index, key in enumerate(zip(size_bins.tolist(), score_bins.tolist())):
        groups.setdefault(key, []).append(index)
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.arange(len(boxes_cpu))
    singleton_count = 0
    for key in sorted(groups):
        members = torch.tensor(groups[key], dtype=torch.long)
        if len(members) < 2:
            singleton_count += 1
            continue
        order = members[torch.randperm(len(members), generator=generator)]
        permutation[order] = order.roll(1)
    changed = permutation != torch.arange(len(permutation))
    size_difference = (sizes - sizes[permutation]).abs()[changed]
    score_difference = (scores - scores[permutation]).abs()[changed]
    report = dict(query_count=len(permutation), changed_count=int(changed.sum()),
        changed_fraction=float(changed.float().mean()) if len(changed) else 0.,
        singleton_count=singleton_count, log2_size_bin_width=.5, confidence_bin_width=.1,
        mean_log2_size_difference=float(size_difference.mean()) if changed.any() else 0.,
        max_log2_size_difference=float(size_difference.max()) if changed.any() else 0.,
        mean_confidence_difference=float(score_difference.mean()) if changed.any() else 0.,
        max_confidence_difference=float(score_difference.max()) if changed.any() else 0.)
    return permutation.to(boxes.device), report
