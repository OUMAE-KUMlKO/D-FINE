"""Skip only the unused geometry softmax in G5's eval/no-grad path.

The corrected-logit softmax in Integral remains active. Other consumers of
PredictionStripHead._distribution_geometry retain its default probabilities.
"""


class G5UnusedProbability:
    def __init__(self, model):
        self.model = model
        self._restores = []
        self._enabled_heads = 0

    def __enter__(self):
        if self._restores:
            raise RuntimeError('Probability omission context is already active')
        if self.model.training:
            raise ValueError('Probability omission requires an eval model')
        heads = self.model.refiner.heads
        if len(heads) != 6 or any(head.training for head in heads):
            raise ValueError('Probability omission requires six eval G5 heads')
        self._enabled_heads = 0
        for head in heads:
            name = '_omit_geometry_probabilities'
            self._restores.append((head, name in vars(head), vars(head).get(name)))
            setattr(head, name, True)
            self._enabled_heads += 1
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for head, existed, original in reversed(self._restores):
            if existed:
                head._omit_geometry_probabilities = original
            else:
                delattr(head, '_omit_geometry_probabilities')
        self._restores.clear()

    def report(self):
        return {'enabled_heads': self._enabled_heads}
