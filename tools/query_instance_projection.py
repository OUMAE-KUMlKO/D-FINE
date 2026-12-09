"""Training-only projection for first/final decoder instance supervision."""

import torch
from torch import nn


PROJECTION_PREFIX = 'instance_projection.'
PROJECTION_SHAPES = {
    PROJECTION_PREFIX + 'fc1.weight': (128, 256),
    PROJECTION_PREFIX + 'fc1.bias': (128,),
    PROJECTION_PREFIX + 'fc2.weight': (64, 128),
    PROJECTION_PREFIX + 'fc2.bias': (64,),
}


class InstanceProjection(nn.Module):
    """Shared 256-to-64 projector with no affine normalization parameters."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(256, elementwise_affine=False)
        self.fc1 = nn.Linear(256, 128)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(128, 64)

    def forward(self, features):
        return self.fc2(self.act(self.fc1(self.norm(features))))


def install_projection(model):
    """Attach CPU-initialized parameters without changing forward or RNG state."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        head = InstanceProjection()
    model.instance_projection = head
    return head


def project_features(head, early, late):
    """Project in float32; only early features and their head path train."""
    with torch.autocast(device_type=early.device.type, enabled=False):
        projected_early = head(early.float())
        with torch.no_grad():
            projected_late = head(late.detach().float())
    return projected_early, projected_late


def detector_state(state):
    """Remove only the training projection for native detector checkpoint export."""
    return {key: value for key, value in state.items()
            if not key.startswith(PROJECTION_PREFIX)}
