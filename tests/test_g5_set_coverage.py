"""Exact GT-set gains, including replacement recovery and overlapping GT."""

import itertools
import unittest

import torch

from tools.analysis.g5_coverage_value import CoverageValueHead
from tools.analysis.g5_set_coverage import (
    SetCoverageValueHead, coverage_utility, marginal_values, coverage_change,
)


def brute_utility(utility, selected):
    return utility[list(selected)].amax(0).sum() if selected else utility.new_tensor(0.)


class SetCoverageTest(unittest.TestCase):
    def test_union_and_nearest_keep_threshold_and_continuous_quality(self):
        gt = torch.tensor([[.25, .5, .25, .5], [.5, .5, .25, .5]], dtype=torch.float64)
        boxes = torch.tensor([[.375, .5, .5, .5], [.25, .5, .25, .5],
                              [.25, .5, .125, .25]], dtype=torch.float64, requires_grad=True)
        union = coverage_utility(boxes, gt)
        expected = torch.tensor([[1.0025, 1.0025], [1.005, 0.], [.00125, 0.]])
        torch.testing.assert_close(union, expected)
        self.assertEqual(union.dtype, torch.float32)
        self.assertFalse(union.requires_grad)
        # A tied nearest GT uses the first owner; subthreshold IoU is retained.
        expected[0, 1] = 0
        torch.testing.assert_close(coverage_utility(boxes, gt, definition="nearest"), expected)

    def test_quality_weight_can_be_zero_and_definition_is_explicit(self):
        boxes = torch.tensor([[.5, .5, .5, .5]])
        torch.testing.assert_close(coverage_utility(boxes, boxes, quality_weight=0), torch.ones(1, 1))
        with self.assertRaises(ValueError):
            coverage_utility(boxes, boxes, definition="other")

    def test_all_marginals_match_brute_force_for_every_subset_and_ties(self):
        utility = torch.tensor([
            [[1.003, 0., 0., 0.], [1.003, .002, 0., 0.], [1.001, 1.002, 0., 0.],
             [0., 0., 1.003, 0.], [.001, .001, .001, 0.]],
            [[0., .002, 0., 0.], [0., 1.003, 1.001, 0.], [0., 1.003, 1.001, 0.],
             [1.002, .001, 0., 0.], [0., 0., 0., 0.]],
        ], requires_grad=True)
        subsets = list(itertools.product((False, True), repeat=5))
        masks = torch.tensor(subsets)[None].expand(2, -1, -1)
        actual = marginal_values(utility, masks)
        expected = torch.empty_like(actual)
        for row in range(2):
            for proposal, subset in enumerate(subsets):
                selected = {i for i, present in enumerate(subset) if present}
                for candidate in range(5):
                    remainder = selected - {candidate}
                    expected[row, proposal, candidate] = (
                        brute_utility(utility[row], remainder | {candidate})
                        - brute_utility(utility[row], remainder)
                    )
        torch.testing.assert_close(actual, expected, atol=5e-7, rtol=1e-5)
        torch.testing.assert_close(marginal_values(utility, masks[:, 13]), actual[:, 13])
        self.assertFalse(actual.requires_grad)

    def test_same_remainder_differences_include_recovery_and_removal_loss(self):
        utility = torch.tensor([[[1., 0., 0.], [0., 1., 0.], [1., 1., 0.],
                                 [0., 0., 1.], [0., 0., 0.]]])
        selected = {0, 1}
        masks = torch.tensor([[[False, True, False, False, False],
                               [True, False, False, False, False]]])
        values = marginal_values(utility, masks)
        for old in selected:
            for incoming in (2, 3, 4):
                predicted_target = values[0, old, incoming] - values[0, old, old]
                expected = (brute_utility(utility[0], (selected - {old}) | {incoming})
                            - brute_utility(utility[0], selected))
                torch.testing.assert_close(predicted_target, expected)
        self.assertEqual(float(values[0, 0, 2]), 1.)  # Restores the removed GT.
        self.assertEqual(float(values[0, 0, 4] - values[0, 0, 0]), -1.)
        duplicate = torch.tensor([[[1., 0.], [1., 0.], [1., 1.]]])
        torch.testing.assert_close(marginal_values(duplicate, torch.tensor([[True, True, False]])),
                                   torch.tensor([[0., 0., 1.]]))

    def test_coverage_change_counts_every_gt_and_ignores_quality_only_edges(self):
        utility = torch.tensor([
            [[1.005, 0., 0.], [1.004, 0., 0.], [1.002, 1.003, 0.], [0., 0., 1.003]],
            [[1.005, 0., 0.], [0., 1.005, 0.], [0., 1.002, 0.], [0., 0., .004]],
        ], requires_grad=True)
        changes = coverage_change(utility, torch.tensor([[2, 3], [2, 3]]), num_queries=2)
        expected = {"gained": [2, 0], "lost": [0, 1], "net": [2, -1],
                    "original_covered": [1, 2], "selected_covered": [3, 1]}
        for key, values in expected.items():
            torch.testing.assert_close(changes[key], torch.tensor(values))
            self.assertFalse(changes[key].requires_grad)

    def test_empty_gt_and_single_candidate_have_well_defined_values(self):
        boxes = torch.zeros(3, 4, requires_grad=True)
        empty = coverage_utility(boxes, torch.empty(0, 4))
        self.assertEqual(tuple(empty.shape), (3, 0))
        mask = torch.tensor([[True, False, False]])
        torch.testing.assert_close(marginal_values(empty[None], mask), torch.zeros(1, 3))
        torch.testing.assert_close(marginal_values(empty[None], mask[:, None]), torch.zeros(1, 1, 3))
        changes = coverage_change(empty[None], torch.tensor([[2]]), num_queries=1)
        self.assertTrue(all(int(value[0]) == 0 for value in changes.values()))
        singleton = torch.tensor([[[1.005, 1.005]]])
        for selected in (True, False):
            torch.testing.assert_close(marginal_values(singleton, torch.tensor([[selected]])),
                                       torch.tensor([[2.01]]))

    def test_softplus_head_exceeds_one_and_preserves_checkpoint_and_gradients(self):
        old_head = CoverageValueHead()
        head = SetCoverageValueHead()
        head.load_state_dict(old_head.state_dict(), strict=True)
        self.assertEqual(sum(parameter.numel() for parameter in head.parameters()), 1153)
        with torch.no_grad():
            for parameter in head.parameters():
                parameter.zero_()
            head.net[-1].bias.fill_(2.)
        output = head(torch.zeros(2, 3, 34))
        self.assertEqual(tuple(output.shape), (2, 3))
        self.assertTrue(bool((output > 1).all()))
        output.sum().backward()
        self.assertGreater(float(head.net[-1].bias.grad), 0.)
        self.assertTrue(all(bool(torch.isfinite(parameter.grad).all()) for parameter in head.parameters()))


if __name__ == "__main__":
    unittest.main()
