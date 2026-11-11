"""Set coverage, trustworthy removals, and bounded replacement examples."""

import unittest

import torch
from torch import nn

from tools.analysis.g5_coverage_value import (
    CoverageValueHead, coverage_owner, coverage_values, coverage_change,
    prepare_coverage_pool, coverage_features, redundant_candidates,
    select_coverage_swaps,
)


POLICY = {"enabled": True, "margin": 0., "max_swaps": 8,
          "remove_candidates": 8, "incoming_candidates": 32}
GATE = {"enabled": True, "reference_exists_threshold": .5,
        "reference_class_threshold": .05, "relation_threshold": .75}


def prepared_pool(values, edges=()):
    state = torch.zeros(1, len(values), 32)
    state[0, :, 0] = torch.tensor(values)
    n = len(values)
    neighbors = torch.arange(n)[None, None].expand(1, n, n).clone()
    valid = torch.ones_like(neighbors, dtype=torch.bool)
    effective = torch.zeros_like(neighbors, dtype=torch.float32)
    for i, j in edges:
        effective[0, i, j] = 1
    return {"state": state, "neighbor_indices": neighbors, "neighbor_valid": valid,
            "effective_relation": effective, "pair_iou": effective.clone()}


class CoverageOracle(nn.Module):
    def forward(self, features):
        return (features[..., 0] - features[..., 32]).clamp(0, 1)


class CoverageValueTest(unittest.TestCase):
    def test_geometry_owner_is_single_assignment_thresholded_and_class_free(self):
        gt = torch.tensor([[.25, .25, .25, .25], [.75, .75, .25, .25]])
        boxes = torch.tensor([[.25, .25, .25, .25], [.75, .75, .25, .25],
                              [.25, .25, .5, .25], [.5, .5, .1, .1]])
        torch.testing.assert_close(coverage_owner(boxes, gt), torch.tensor([0, 1, 0, -1]))
        torch.testing.assert_close(coverage_owner(boxes, gt[:0]), torch.full((4,), -1))
        self.assertEqual(int(coverage_owner(boxes[:1], gt[:1].repeat(2, 1))[0]), 0)

    def test_coverage_values_count_instances_not_duplicate_quality(self):
        owner = torch.tensor([[0, 0, 1, -1, 2]])
        selected = torch.tensor([[True, True, True, False, False]])
        expected = torch.tensor([[0., 0., 1., 0., 1.]])
        torch.testing.assert_close(coverage_values(owner, selected), expected)
        proposals = torch.stack((selected, torch.zeros_like(selected)), dim=1)
        values = coverage_values(owner, proposals)
        torch.testing.assert_close(values[:, 0], expected)
        torch.testing.assert_close(values[:, 1], torch.tensor([[1., 1., 1., 0., 1.]]))
        improved_duplicate = coverage_change(owner, torch.tensor([[0, 1]]), num_queries=2)
        self.assertEqual(int(improved_duplicate["net"][0]), 0)
        new_instance = coverage_change(owner, torch.tensor([[0, 2]]), num_queries=2)
        self.assertEqual({k: int(v[0]) for k, v in new_instance.items()},
                         {"gained": 1, "lost": 0, "net": 1,
                          "original_covered": 1, "selected_covered": 2})

    def test_prepare_only_gates_reference_and_keeps_original_probabilities(self):
        pool = prepared_pool([1., 1.])
        pool.update(boxes=torch.tensor([[[.5, .5, .2, .2], [.5, .5, .2, .2]]]),
                    exists_logits=torch.tensor([[-10., 10.]]),
                    logits=torch.tensor([[[-10.], [10.]]]))
        class FixedRelation(nn.Module):
            def forward(self, values):
                return torch.full_like(values["neighbor_indices"], torch.logit(torch.tensor(.9)),
                                       dtype=torch.float32)
        result = prepare_coverage_pool(pool, FixedRelation(), GATE)
        self.assertAlmostEqual(float(result["effective_relation"][0, 0, 1]), .9, places=6)
        self.assertEqual(float(result["effective_relation"][0, 1, 0]), 0)
        self.assertEqual(float(result["effective_relation"][0, 0, 0]), 0)
        self.assertAlmostEqual(float(result["pair_iou"][0, 0, 1]), 1., places=5)
        self.assertEqual(float(pool["effective_relation"].sum()), 0)
        disabled = prepare_coverage_pool(pool, FixedRelation(), dict(GATE, enabled=False))
        self.assertEqual(float(disabled["effective_relation"].sum()), 0)

    def test_context_is_geometry_and_relation_only_and_excludes_self(self):
        pool = prepared_pool([1., 1., 1.], [(0, 0), (1, 0), (1, 2)])
        pool["effective_relation"][0, 1, 0] = .8
        pool["pair_iou"][0, 1, 0] = .3
        selected = torch.tensor([[True, False, False]])
        features = coverage_features(pool, selected)
        torch.testing.assert_close(features[0, 0, 32:], torch.zeros(2))
        torch.testing.assert_close(features[0, 1, 32:], torch.tensor([.8, .3]))
        multiple = coverage_features(pool, torch.stack((selected, ~selected), 1))
        torch.testing.assert_close(multiple[:, 0], features)
        selected[0, 1] = True
        torch.testing.assert_close(redundant_candidates(pool, selected),
                                   torch.tensor([[False, True, False]]))
        head = CoverageValueHead()
        self.assertEqual(sum(p.numel() for p in head.parameters()), 1153)
        self.assertEqual(tuple(head(features).shape), (1, 3))

    def test_new_instance_can_replace_redundancy_but_unique_slots_are_protected(self):
        pool = prepared_pool([1., 1., .05, 1., 1.], [(0, 1), (1, 0), (4, 0), (4, 1)])
        selected = select_coverage_swaps(pool, CoverageOracle(), POLICY, num_queries=3)
        # Slot 2 has low predicted value, but no trustworthy duplicate: retain it.
        torch.testing.assert_close(selected, torch.tensor([[3, 1, 2]]))
        pool["effective_relation"].zero_()
        unchanged = select_coverage_swaps(pool, CoverageOracle(), POLICY, num_queries=3)
        torch.testing.assert_close(unchanged, torch.tensor([[0, 1, 2]]))

    def test_proposals_are_recomputed_against_the_same_remaining_set(self):
        pool = prepared_pool([1., 1., .4, 1.], [(0, 1), (3, 0)])
        selected = select_coverage_swaps(pool, CoverageOracle(), POLICY, num_queries=2)
        # Incoming 3 has zero value against S, but value one after removing 0.
        torch.testing.assert_close(selected, torch.tensor([[3, 1]]))

    def test_removed_candidates_cannot_cycle_back_and_policy_can_be_disabled(self):
        pool = prepared_pool([0., 1., 2.], [(i, j) for i in range(3) for j in range(3) if i != j])
        pool["pair_iou"] = ((torch.arange(3) + 1) / 4)[None, None].expand(1, 3, 3).clone()
        class CyclicPredictions(nn.Module):
            def forward(self, features):
                table = features.new_tensor([[.5, 0., 1.], [1., .5, 0.], [0., 1., .5]])
                return table[features[..., 0].long(), (features[..., 33] * 4).round().long() - 1]
        selected = select_coverage_swaps(pool, CyclicPredictions(), POLICY, num_queries=2)
        torch.testing.assert_close(selected, torch.tensor([[2, 1]]))
        self.assertEqual(len(selected[0].unique()), 2)
        original = select_coverage_swaps(pool, CyclicPredictions(), dict(POLICY, enabled=False), num_queries=2)
        torch.testing.assert_close(original, torch.tensor([[0, 1]]))


if __name__ == "__main__":
    unittest.main()
