"""Temporary intervention on C scoring only; shared Q evidence stays intact."""


class CScoreStrength:
    def __init__(self, frontend, alpha):
        if alpha not in (0, .5, 1):
            raise ValueError('This diagnostic fixes alpha to 0, 0.5 or 1')
        if not frontend.use_boundary_score or frontend.selection_penalty != 0:
            raise ValueError('Expected ordinary C scoring without a selection penalty')
        self.frontend, self.alpha, self.handle = frontend, float(alpha), None

    def __enter__(self):
        if self.handle is not None:
            raise RuntimeError('Do not enter the same intervention twice')
        self.handle = self.frontend.delta_projection.register_forward_hook(
            lambda module, inputs, output: output if self.alpha == 1 else output * self.alpha)
        return self

    def __exit__(self, *exc):
        self.handle.remove()
        self.handle = None
