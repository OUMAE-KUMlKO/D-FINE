"""CPU-only regression for logging a synchronized AMP gradient-overflow skip."""
import json
from types import SimpleNamespace
import unittest

from tools import train_c_native_anchor_pair as pair


class ScalerStub:
    def __init__(self):
        self.state = dict(scale=256., _growth_tracker=3)

    def get_scale(self):
        return self.state['scale']

    def get_backoff_factor(self):
        return .5

    def step(self, optimizer):
        optimizer.steps += 1

    def update(self, new_scale=None):
        if new_scale is None:
            self.state['_growth_tracker'] += 1
        else:
            self.state['scale'] = new_scale

    def state_dict(self):
        return dict(self.state)

    def load_state_dict(self, state):
        self.state = dict(state)


class GradientLoggingTests(unittest.TestCase):
    def test_finite_and_nonfinite_norms_preserve_paired_update_or_skip(self):
        for norm, kind in ((2.5, None), (float('inf'), 'inf'),
                           (float('-inf'), '-inf'), (float('nan'), 'nan')):
            with self.subTest(kind=kind):
                fields = pair.gradient_norm_log(norm)
                finite = kind is None
                self.assertEqual(fields['preclip_norm_finite'], finite)
                self.assertEqual(fields['preclip_norm_nonfinite'], kind)
                self.assertEqual(fields['preclip_norm'], 2.5 if finite else None)
                optimizers = {arm: SimpleNamespace(steps=0) for arm in ('control', 'shared')}
                scalers = {arm: ScalerStub() for arm in optimizers}
                stepped = pair.paired_optimizer_step(optimizers, scalers, finite)
                self.assertEqual(stepped, finite)
                self.assertEqual([opt.steps for opt in optimizers.values()], [int(finite)] * 2)
                self.assertEqual(scalers['control'].state_dict(), scalers['shared'].state_dict())
                self.assertEqual(scalers['control'].get_scale(), 256. if finite else 128.)
                self.assertEqual(scalers['control'].state['_growth_tracker'], 4 if finite else 0)
                row = dict(loss=1., anchor=dict(mixed_vfl=1.), **fields)
                encoded = json.dumps(dict(arms=dict(control=row), successful_updates=int(stepped),
                                          skipped_updates=int(not stepped)), allow_nan=False)
                self.assertEqual(json.loads(encoded)['arms']['control'], row)

    def test_nonfinite_loss_or_anchor_is_not_silently_sanitized(self):
        for field in ('loss', 'anchor'):
            with self.subTest(field=field):
                row = dict(loss=1., anchor=dict(mixed_vfl=1.), **pair.gradient_norm_log(float('inf')))
                if field == 'loss':
                    row['loss'] = float('nan')
                else:
                    row['anchor']['mixed_vfl'] = float('inf')
                with self.assertRaises(ValueError):
                    json.dumps(row, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
