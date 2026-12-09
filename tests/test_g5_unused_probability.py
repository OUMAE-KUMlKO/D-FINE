"""The optional geometry probability is dead in G5; decode probabilities are not."""
import importlib
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn

from src.zoo.dfine.pred_strip_head import PredictionStripHead
from src.zoo.dfine.strip_probability_head import StripProbabilityHead
from src.zoo.dfine.dfine_decoder import Integral


class UnusedProbabilityTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(Path('tools/g5_unused_probability.py').is_file(),
                        'The inference-only probability omission is not implemented')
        self.Context = importlib.import_module('tools.g5_unused_probability').G5UnusedProbability
        torch.manual_seed(34)
        self.model = nn.Module()
        self.model.refiner = nn.Module()
        self.model.refiner.heads = nn.ModuleList([
            StripProbabilityHead(4, 4, hidden_dim=4, normal_points=7,
                                 use_log_prior=False, query_fusion='channel_gate')
            for _ in range(6)])
        self.model.eval()
        with torch.no_grad():
            for head in self.model.refiner.heads:
                head.score_head[-1].weight.normal_(std=.03)
                head.query_projection.weight.normal_(std=.02)
        self.feature = torch.randn(1, 4, 8, 8)
        self.queries = torch.randn(1, 2, 4)
        self.boxes = torch.tensor([[[.45, .45, .25, .3], [.7, .6, .15, .2]]])
        self.distribution = dict(pred_corners=torch.randn(1, 2, 132),
                                 ref_points=self.boxes.clone(),
                                 up=torch.tensor([.5]), reg_scale=torch.tensor([4.]))

    def run_head(self, head=None):
        return (head or self.model.refiner.heads[0])(
            self.feature, self.queries, self.boxes, (64, 64), self.distribution)

    def equal(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    def test_geometry_default_probabilities_and_omitted_positions_are_exact(self):
        for case in ('normal', 'nonfinite_logits', 'invalid_refs', 'invalid_scale'):
            with self.subTest(case=case), torch.no_grad():
                data = {key: value.clone() for key, value in self.distribution.items()}
                data['pred_corners'] = data['pred_corners'].reshape(2, 132)
                data['ref_points'] = data['ref_points'].reshape(2, 4)
                if case == 'nonfinite_logits':
                    data['pred_corners'][0, 0] = float('nan')
                elif case == 'invalid_refs':
                    data['ref_points'][0, 2] = -1
                elif case == 'invalid_scale':
                    data['reg_scale'][0] = 0
                expected = PredictionStripHead._distribution_geometry(data, 2, 'cpu')
                actual = PredictionStripHead._distribution_geometry(
                    data, 2, 'cpu', return_probabilities=False)
                self.assertIsInstance(expected[1], torch.Tensor)
                self.assertIsNone(actual[1])
                self.equal(actual[0], expected[0])
                self.equal(actual[2], expected[2])

    def test_real_head_saves_only_extra_softmax_and_preserves_decode(self):
        counts = {'softmax': 0, 'integral': 0}
        softmax, integral = torch.Tensor.softmax, Integral.forward
        def counted_softmax(tensor, *args, **kwargs):
            counts['softmax'] += 1
            return softmax(tensor, *args, **kwargs)
        def counted_integral(module, *args, **kwargs):
            counts['integral'] += 1
            return integral(module, *args, **kwargs)
        with torch.no_grad(), patch.object(torch.Tensor, 'softmax', counted_softmax), \
                patch.object(Integral, 'forward', counted_integral):
            expected = [self.run_head(head) for head in self.model.refiner.heads]
            self.assertEqual(counts, dict(softmax=12, integral=6))
            counts.update(softmax=0, integral=0)
            with self.Context(self.model) as context:
                actual = [self.run_head(head) for head in self.model.refiner.heads]
                self.assertEqual(context.report()['enabled_heads'], 6)
            self.assertEqual(counts, dict(softmax=6, integral=6))
        self.equal(actual, expected)

    def test_head_mixed_invalid_input_keeps_all_outputs_exact(self):
        self.queries[0, 0, 0] = float('nan')
        self.distribution['pred_corners'][0, 1, 0] = float('inf')
        with torch.no_grad():
            expected = self.run_head()
            with self.Context(self.model):
                actual = self.run_head()
        self.equal(actual, expected)
        self.assertFalse(actual['refinement_mask'].any())

    def test_grad_enabled_and_head_training_keep_original_geometry_probability(self):
        original = PredictionStripHead._distribution_geometry
        seen = []
        def observed(*args, **kwargs):
            result = original(*args, **kwargs)
            seen.append(result[1] is not None)
            return result
        with self.Context(self.model), patch.object(
                PredictionStripHead, '_distribution_geometry', staticmethod(observed)):
            self.run_head()
            with torch.no_grad():
                self.run_head()
                self.model.refiner.heads[0].train()
                self.run_head()
        self.assertEqual(seen, [True, False, True])

    def test_context_restores_existing_attributes_after_exception(self):
        heads = self.model.refiner.heads
        heads[0]._omit_geometry_probabilities = False
        heads[1]._omit_geometry_probabilities = True
        state = [(name, id(value)) for name, value in self.model.state_dict(keep_vars=True).items()]
        with self.assertRaisesRegex(RuntimeError, 'deliberate'):
            with self.Context(self.model):
                self.assertTrue(all(head._omit_geometry_probabilities for head in heads))
                raise RuntimeError('deliberate')
        self.assertIs(heads[0]._omit_geometry_probabilities, False)
        self.assertIs(heads[1]._omit_geometry_probabilities, True)
        self.assertTrue(all(not hasattr(head, '_omit_geometry_probabilities') for head in heads[2:]))
        self.assertEqual(state, [(name, id(value)) for name, value in self.model.state_dict(keep_vars=True).items()])

    def test_training_model_is_rejected_without_mutation(self):
        self.model.train()
        with self.assertRaisesRegex(ValueError, 'eval'):
            with self.Context(self.model):
                pass
        self.assertTrue(all(not hasattr(head, '_omit_geometry_probabilities')
                            for head in self.model.refiner.heads))


if __name__ == '__main__':
    unittest.main()
