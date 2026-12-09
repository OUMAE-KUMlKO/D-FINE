"""Change only the sampler's leaf gradient; retain full detector supervision."""
import torch


class FinalOnlySamplingGradient:
    def __init__(self, weight):
        self.weight = weight
        self.preparing = False
        self.pending = None
        self.last_target = None
        self.replacements = 0

    def prepare(self, losses, scale=1.):
        if self.pending is not None:
            raise RuntimeError('Previous sampler gradient was not consumed')
        self.preparing = True
        try:
            localization = losses['loss_bbox'] + losses['loss_giou']
            gradient, = torch.autograd.grad(localization * scale, self.weight, retain_graph=True)
        finally:
            self.preparing = False
        self.pending = gradient.detach()
        self.last_target = self.pending

    def replace(self, gradient):
        if self.preparing:
            return gradient
        if self.pending is None:
            raise RuntimeError('Missing final localization gradient before backward')
        result, self.pending = self.pending, None
        self.replacements += 1
        return result

    def __enter__(self):
        self.handle = self.weight.register_hook(self.replace)
        return self

    def __exit__(self, *args):
        self.handle.remove()
