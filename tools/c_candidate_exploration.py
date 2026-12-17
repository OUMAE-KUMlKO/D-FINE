"""Force matched probe positions for training-image counterfactual diagnostics.

This parameter-free intervention is not an inference selector. It changes only
temporary sorting scores, so the frontend keeps its normal evidence gathers.
"""

import torch
from torch import nn


class CandidateExplorationSelector(nn.Module):
    def __init__(self, mode='A'):
        super().__init__()
        self.mode = mode
        self.class_aware = False
        self.enabled = False
        self.image_id = None
        self.last_selected = None
        self.last_probe_pool_indices = None
        self.last_original_selected = None

    def set_probe(self, image_id):
        self.image_id = int(image_id)

    def forward(self, scores, fused_evidence, pool_memory=None):
        if scores.ndim != 2 or scores.shape[0] != 1 or scores.shape[1] < 390:
            raise ValueError('Probe contexts require B=1 and at least 390 candidates')
        if self.image_id is None:
            raise ValueError('Call set_probe(image_id) before selecting probe contexts')
        if self.mode not in ('A', 'B'):
            raise ValueError('Probe context must be A or B')
        order = scores.detach().argsort(dim=1, descending=True, stable=True)[0].cpu()
        generator = torch.Generator(device='cpu').manual_seed(self.image_id)
        unselected = order[300:]
        probes = torch.cat([part[torch.randperm(len(part), generator=generator)[:20]]
                            for part in torch.tensor_split(unselected, 3)])
        if self.mode == 'A':
            selected = torch.cat((order[:240], probes))
        else:
            available = unselected[~torch.isin(unselected, probes)]
            extra = available[torch.randperm(len(available), generator=generator)[:30]]
            selected = torch.cat((order[:210], extra, probes))
        self.last_selected = selected[None].to(scores.device)
        self.last_probe_pool_indices = probes[None].to(scores.device)
        self.last_original_selected = order[:300][None].to(scores.device)
        forced_scores = torch.full_like(scores, -1., dtype=torch.float32)
        values = torch.arange(300, 0, -1, dtype=torch.float32, device=scores.device)[None]
        return forced_scores.scatter_(1, self.last_selected, values)
