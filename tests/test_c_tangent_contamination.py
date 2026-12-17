import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector


class TangentContaminationTest(unittest.TestCase):
    def test_proxy_masks_preserve_own_overlap_and_all_polluted_groups(self):
        from tools.diagnose_c_tangent_contamination import contamination_masks
        grid = torch.full((3, 1, 3, 2, 2), .7)
        grid[0, 0, :, 0, 0] = torch.tensor([.1, .7, .3])
        valid = torch.ones(grid.shape[:-1], dtype=torch.bool)
        valid[0, 0, 0, 1] = False
        gt = torch.tensor([[0., 0., .4, 1.], [.6, 0., 1., 1.], [.2, 0., .8, 1.]])
        args = (grid, valid, gt, torch.tensor([0, 1]), torch.tensor([0, 1]),
                torch.tensor([True, False, False]))
        result = contamination_masks(*args, seed=12)
        oracle = result['oracle_valid']
        self.assertFalse(bool(oracle[0, 0, 1, 0]))
        self.assertTrue(bool(oracle[0, 0, 2, 0]))  # Own GT takes priority over overlapping neighbors.
        self.assertTrue(torch.equal(oracle[0, :, :, 1], valid[0, :, :, 1]))
        self.assertTrue(torch.equal(oracle[1:], valid[1:]))
        self.assertEqual(result['counts']['fully_polluted_groups_preserved'], 1)
        self.assertEqual(result['counts']['effective_removed_points'], 1)
        self.assertEqual(result['counts']['proxy_polluted_points'], 3)
        self.assertEqual(result['counts']['valid_points_small_matches'], 5)
        for control in result['random_valid']:
            self.assertTrue(torch.equal(oracle.sum(-2), control.sum(-2)))
            self.assertTrue(torch.equal(control[1:], valid[1:]))
            self.assertFalse(bool((control & ~valid).any()))
        repeated = contamination_masks(*args, seed=12)
        for first, second in zip(result['random_valid'], repeated['random_valid']):
            self.assertTrue(torch.equal(first, second))

    def test_reaggregation_and_ranking_definitions(self):
        from tools.diagnose_c_tangent_contamination import aggregate_samples, candidate_metrics
        samples = torch.tensor([1., 9., 3.]).reshape(1, 1, 3, 1, 1)
        keep = torch.tensor([True, False, True]).reshape(1, 1, 3, 1)
        self.assertEqual(float(aggregate_samples(samples, keep).item()), 2.)
        self.assertEqual(float(aggregate_samples(samples, torch.zeros_like(keep)).item()), 0.)
        logits = torch.tensor([[1., 3.], [2., 0.], [1., -2.], [1., 0.]])
        result = candidate_metrics(logits, torch.tensor([0, 2, 3]), torch.tensor([0, 0, 0]), num_queries=2)
        self.assertTrue(torch.equal(result['gt_rank'], torch.tensor([2, 3, 4])))
        self.assertTrue(torch.equal(result['max_rank'], torch.tensor([1, 3, 4])))
        self.assertTrue(torch.equal(result['correct_selected'], torch.tensor([False, False, False])))

    def test_single_sampling_observer_preserves_forward_and_rescores_without_sampling(self):
        from tools.diagnose_c_tangent_contamination import BoundarySampleCapture, rescore_pool
        torch.manual_seed(12)
        model = TinyPoolDetector()
        with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sampling:
            original = model()
            original_calls = sampling.call_count
            original_pool = model.last_pool
        with BoundarySampleCapture(model.frontend) as capture:
            current = model()
            self.assertEqual(capture.boundary_grid_samples, original_calls)
            self.assertEqual(capture.grid_samples, original_calls)
            observed_calls = capture.grid_samples
            logits = rescore_pool(model.frontend, model.score, capture.pool,
                                  capture.samples, capture.valid)
            self.assertEqual(capture.grid_samples, observed_calls)
            self.assertTrue(torch.equal(logits, original_pool['logits']))
            self.assertEqual(capture.grid.shape, (1, 400, 4, 3, 3, 2))
            self.assertTrue(torch.equal(capture.pool['selected_boundary_evidence'],
                                        original_pool['selected_boundary_evidence']))
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(torch.equal(original[key], current[key]), key)
        self.assertNotIn('_structured_boundary_evidence', vars(model.frontend))
        self.assertNotIn('_boundary_grid', vars(model.frontend))


if __name__ == '__main__':
    unittest.main()
