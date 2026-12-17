"""Change only the content reconstruction of the retained C + sampling + G5."""
import torch

from tools.query_boundary_content import BoundaryContentReconstruction

CONTENT_ABLATIONS = ('sampling_only', 'no_boundary')


class AblatedBoundaryContent(BoundaryContentReconstruction):
    def __init__(self, content_ablation):
        if content_ablation not in CONTENT_ABLATIONS:
            raise ValueError(f'Unknown content ablation: {content_ablation}')
        super().__init__()
        self.content_ablation = content_ablation
        if content_ablation == 'sampling_only':
            self.requires_grad_(False)

    def forward(self, q, u, e):
        if self.content_ablation == 'sampling_only':
            return q
        # Replace only the content condition. The live evidence stored by the
        # existing bridge still reaches C scoring and the original sampler.
        # Keep evidence_condition.bias and its original trainable projection.
        return super().forward(q, u, torch.zeros_like(e))


def configure_content_ablation(model, content_ablation):
    previous = model.boundary_content.head
    reference = next(previous.parameters())
    with torch.random.fork_rng(devices=[]):
        head = AblatedBoundaryContent(content_ablation).to(
            device=reference.device, dtype=reference.dtype)
    head.load_state_dict(previous.state_dict(), strict=True)
    model.boundary_content.head = head
    return model
