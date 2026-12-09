"""Protect frozen sampling and the boundary-conditioned content intervention."""
import importlib
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F


class BoundaryContentTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.query_boundary_content'),
                             'boundary content diagnostic helper is missing')
        self.helper = importlib.import_module('tools.query_boundary_content')
        torch.manual_seed(17)

    def test_capture_keeps_native_output_and_uses_only_original_samples(self):
        path = Path(__file__).resolve().parents[1] / (
            'output/g5_final_sampling_long40_20261128/source/src/zoo/dfine/utils.py')
        spec = importlib.util.spec_from_file_location('frozen_attention_utils', path)
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        shapes = [(5, 7), (3, 4), (2, 2)]
        values = [torch.randn(2, 8, 32, h*w) for h, w in shapes]
        # Include off-image points, which must retain zero padding semantics.
        locations = torch.rand(2, 9, 8, 12, 2) * 1.6 - .3
        weights = torch.randn(2, 9, 8, 12).softmax(-1)
        expected = native.deformable_attention_core_func_v2(
            values, shapes, locations, weights, [3, 6, 3])
        capture = self.helper.CapturingAttentionCore()
        with patch.object(F, 'grid_sample', wraps=F.grid_sample) as sampler:
            actual = capture(values, shapes, locations, weights, [3, 6, 3])
        self.assertEqual(sampler.call_count, 3)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(tuple(capture.scale_content.shape), (2, 9, 3, 256))
        self.assertEqual(tuple(capture.scale_mass.shape), (2, 9, 8, 3))
        torch.testing.assert_close(capture.scale_content.sum(-2), expected,
                                   rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(capture.scale_mass.sum(-1), torch.ones(2, 9, 8))

    def test_zero_initialization_learns_and_requires_real_content(self):
        head = self.helper.BoundaryContentReconstruction()
        q, u, e = torch.randn(6, 256), torch.randn(6, 3, 256), torch.randn(6, 384)
        torch.testing.assert_close(head(q, u, e), q, rtol=0, atol=0)
        objective = torch.randn_like(q)
        optimizer = torch.optim.SGD(head.parameters(), lr=.1)
        ((head(q, u, e) - objective).square().mean()).backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in head.parameters()
                               if p.grad is not None), 0.)
        optimizer.step()
        updated = head(q, u, e)
        self.assertGreater((updated-q).abs().max().item(), 0.)
        self.assertGreater((updated-head(q, u, e.flip(0))).abs().max().item(), 0.)
        self.assertGreater((updated-head(q, u.flip(0), e)).abs().max().item(), 0.)
        torch.testing.assert_close(head(q, torch.zeros_like(u), e), q, rtol=0, atol=0)

    def test_permutation_is_reproducible_bijection_within_size_score_bins(self):
        boxes = torch.tensor([[.1,.2,.05,.05], [.8,.2,.052,.052],
                              [.4,.5,.20,.20], [.7,.8,.21,.21],
                              [.5,.5,.01,.01]])
        scores = torch.tensor([.25,.29,.45,.49,.95])
        perm, report = self.helper.matched_evidence_permutation(boxes, scores, seed=3)
        repeated, _ = self.helper.matched_evidence_permutation(boxes, scores, seed=3)
        torch.testing.assert_close(perm, repeated, rtol=0, atol=0)
        self.assertEqual(sorted(perm.tolist()), list(range(5)))
        self.assertEqual(perm.tolist(), [1, 0, 3, 2, 4])
        self.assertEqual(report['changed_count'], 4)
        self.assertAlmostEqual(report['changed_fraction'], .8)
        self.assertEqual(report['singleton_count'], 1)
        self.assertLess(report['max_log2_size_difference'], .5)
        self.assertLess(report['max_confidence_difference'], .1)


if __name__ == '__main__':
    unittest.main()
