import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector


class CNativeClassRankingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.model = TinyPoolDetector()

    def test_default_and_explicit_off_are_identical(self):
        original = self.model()
        original_pool = self.model.last_pool
        self.model.frontend.rank_by_native_class = False
        current = self.model()
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(torch.equal(original[key], current[key]), key)
        for key, value in original_pool.items():
            self.assertTrue(torch.equal(value, self.model.last_pool[key]), key)

    def test_native_class_selection_preserves_pool_and_adds_no_parameters_or_sampling(self):
        parameter_count = sum(p.numel() for p in self.model.parameters())
        state_keys = set(self.model.state_dict())
        with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sampling:
            self.model()
            self.assertEqual(sampling.call_count, 1)
            original_pool = self.model.last_pool
            self.model.frontend.rank_by_native_class = True
            self.model()
            self.assertEqual(sampling.call_count, 2)
        current = self.model.last_pool
        for key in ('ids', 'memory', 'boxes', 'coarse_unact', 'base_logits', 'logits', 'boundary_delta'):
            self.assertTrue(torch.equal(original_pool[key], current[key]), key)
        native_class = current['base_logits'].argmax(-1, keepdim=True)
        expected = current['logits'].gather(-1, native_class).squeeze(-1)
        self.assertTrue(torch.equal(expected, current['selection_scores']))
        selected = expected.argsort(dim=1, descending=True, stable=True)[:, :300]
        self.assertTrue(torch.equal(selected, current['selected_local']))
        self.assertFalse(torch.equal(original_pool['selected_local'], current['selected_local']))
        unchanged_class = native_class.squeeze(-1) == current['logits'].argmax(-1)
        self.assertTrue(bool(unchanged_class.any()))
        self.assertTrue(bool((~unchanged_class).any()))
        maximum = current['logits'].amax(-1)
        self.assertTrue(torch.equal(expected[unchanged_class], maximum[unchanged_class]))
        self.assertTrue(bool((expected[~unchanged_class] <= maximum[~unchanged_class]).all()))
        for batch, old_selected in enumerate(original_pool['selected_local']):
            retained = old_selected[unchanged_class[batch, old_selected]]
            self.assertTrue(bool(torch.isin(retained, current['selected_local'][batch]).all()))
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), parameter_count)
        self.assertEqual(set(self.model.state_dict()), state_keys)


if __name__ == '__main__':
    unittest.main()
