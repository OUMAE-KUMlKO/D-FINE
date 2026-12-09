import importlib
from types import SimpleNamespace
import unittest

import torch


class SharedInferenceProfileTests(unittest.TestCase):
    def setUp(self):
        self.entry = importlib.import_module('tools.profile_shared_g5_inference')

    def test_chunk_override_restores_each_layer_after_failure(self):
        heads = [SimpleNamespace(query_chunk_size=32+i) for i in range(6)]
        model = SimpleNamespace(refiner=SimpleNamespace(heads=heads))
        with self.assertRaisesRegex(RuntimeError, 'deliberate'):
            with self.entry.query_chunks(model, 128):
                self.assertEqual([head.query_chunk_size for head in heads], [128]*6)
                raise RuntimeError('deliberate')
        self.assertEqual([head.query_chunk_size for head in heads], list(range(32, 38)))

    def test_comparison_distinguishes_exact_close_and_failed_outputs(self):
        baseline = dict(pred_boxes=torch.zeros(1, 300, 4), pred_logits=torch.zeros(1, 300, 10))
        exact = self.entry.compare_outputs(baseline, baseline)
        self.assertTrue(exact['passed'])
        self.assertTrue(exact['pred_boxes']['exact'])
        changed = {name: tensor.clone() for name, tensor in baseline.items()}
        changed['pred_boxes'][0, 0, 0] = 5e-6
        changed['pred_logits'][0, 0, 0] = 5e-5
        close = self.entry.compare_outputs(baseline, changed)
        self.assertTrue(close['passed'])
        self.assertFalse(close['pred_boxes']['exact'])
        changed['pred_boxes'][0, 0, 0] = 1e-3
        self.assertFalse(self.entry.compare_outputs(baseline, changed)['passed'])
        changed['pred_boxes'][0, 0, 0] = float('nan')
        nonfinite = self.entry.compare_outputs(baseline, changed)
        self.assertFalse(nonfinite['passed'])
        self.assertFalse(nonfinite['pred_boxes']['finite'])


if __name__ == '__main__':
    unittest.main()
