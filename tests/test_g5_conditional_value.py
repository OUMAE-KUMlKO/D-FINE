"""Small examples for trusted, set-conditioned candidate replacement."""

import unittest

import torch
from torch import nn

from tools.analysis.g5_conditional_value import (
    ConditionalValueHead,
    conditional_features,
    marginal_targets,
    select_conditional_swaps,
    select_trusted_relation,
    trusted_relations,
)


GATE = {"enabled": True, "exists_threshold": .5, "class_threshold": .05,
        "relation_threshold": .75}


def make_pool(quality, same_pairs=()):
    q = torch.tensor(quality, dtype=torch.float32)
    if q.ndim == 1:
        q = q[None]
    batch, count = q.shape
    state = torch.zeros(batch, count, 32)
    state[..., 0] = q
    neighbors = torch.arange(count)[None, None].expand(batch, count, count).clone()
    valid = torch.zeros_like(neighbors, dtype=torch.bool)
    for a, b in same_pairs:
        valid[:, a, b] = True
    return {"state": state, "logits": torch.logit(q.clamp(.001, .999))[..., None],
            "exists_logits": torch.full_like(q, 10), "score": q.clone(),
            "neighbor_indices": neighbors, "neighbor_valid": valid,
            "relation_logits": torch.full_like(neighbors, 30, dtype=torch.float32)}


class GeometricValue(nn.Module):
    def forward(self, features):
        return (features[..., 0] - features[..., 33]).clamp_min(0)


class ConditionalValueTest(unittest.TestCase):
    def test_head_preserves_small_architecture_and_gradients(self):
        head = ConditionalValueHead()
        self.assertEqual(sum(p.numel() for p in head.parameters()), 1153)
        values = head(torch.randn(2, 5, 34))
        self.assertEqual(tuple(values.shape), (2, 5))
        self.assertTrue(bool(((values > 0) & (values < 1)).all()))
        values.sum().backward()
        self.assertTrue(all(p.grad is not None for p in head.parameters()))

    def test_relation_gate_checks_both_endpoints_without_removing_candidates(self):
        pool = make_pool([.8, .7, .6, .01], [(0, 1), (1, 0), (2, 0), (0, 2), (3, 0)])
        pool["relation_logits"].fill_(torch.logit(torch.tensor(.9)))
        pool["exists_logits"][0, 2] = -10
        effective = trusted_relations(pool, GATE)
        self.assertAlmostEqual(float(effective[0, 0, 1]), .6, places=5)
        self.assertAlmostEqual(float(effective[0, 1, 0]), .6, places=5)
        self.assertEqual(int(torch.count_nonzero(effective)), 2)
        disabled = dict(GATE, enabled=False)
        selected = select_trusted_relation(pool, disabled, num_queries=4)
        self.assertTrue(torch.equal(selected, torch.tensor([[0, 1, 2, 3]])))

    def test_context_only_uses_selected_valid_neighbors_and_excludes_self(self):
        pool = make_pool([.7, .6, .5], [(0, 0), (1, 0), (1, 2)])
        pool["effective_relation"] = pool["neighbor_valid"].float() * .8
        selected = torch.tensor([[True, False, False]])
        features = conditional_features(pool, selected)
        self.assertEqual(tuple(features.shape), (1, 3, 34))
        self.assertEqual(float(features[0, 0, 32]), 0)
        torch.testing.assert_close(features[0, 1, 32:], torch.tensor([.8, .56]))
        self.assertEqual(float(features[0, 2, 32]), 0)
        multiple = conditional_features(pool, torch.stack((selected, ~selected), 1))
        torch.testing.assert_close(multiple[:, 0], features)

    def test_targets_leave_out_self_handle_ties_background_and_empty_sets(self):
        owner = torch.tensor([[0, 0, 1, -1, -2, 0]])
        quality = torch.tensor([[.8, .5, .6, 0, .9, .8]])
        selected = torch.tensor([[True, True, True, False, False, False]])
        target = marginal_targets(owner, quality, selected)
        torch.testing.assert_close(target, torch.tensor([[.3, 0, .6, 0, 0, 0]]))
        selected[0, 5] = True
        self.assertEqual(float(marginal_targets(owner, quality, selected)[0, 0]), 0)
        expected = torch.tensor([[.8, .5, .6, 0, 0, .8]])
        torch.testing.assert_close(marginal_targets(owner, quality, torch.zeros_like(selected)), expected)

    def test_swap_values_both_candidates_against_same_remaining_set(self):
        pool = make_pool([.8, .7, .95, .2], [(0, 2), (2, 0)])
        selected = select_conditional_swaps(pool, GeometricValue(), GATE,
                                           max_swaps=2, remove_candidates=2,
                                           incoming_candidates=2, num_queries=2)
        # New candidate 2 improves the same instance represented by 0.
        # Its value before removing 0 is only .15, so a naive difference fails.
        self.assertTrue(torch.equal(selected, torch.tensor([[2, 1]])))

    def test_new_instance_replaces_redundancy_but_no_gain_preserves_original(self):
        pool = make_pool([.8, .7, .4, .1], [(0, 1), (1, 0)])
        selected = select_conditional_swaps(pool, GeometricValue(), GATE,
                                           max_swaps=2, num_queries=2,
                                           remove_candidates=2, incoming_candidates=2)
        self.assertTrue(torch.equal(selected, torch.tensor([[0, 2]])))
        no_gain = make_pool([.8, .7, .4, .1])
        retained = select_conditional_swaps(no_gain, GeometricValue(), GATE,
                                           max_swaps=8, num_queries=2)
        self.assertTrue(torch.equal(retained, torch.tensor([[0, 1]])))

    def test_batched_swaps_are_bounded_unique_and_do_not_read_gt(self):
        class NoGT(dict):
            def __getitem__(self, key):
                if key in ("owner", "quality", "gt_boxes", "gt_labels"):
                    raise AssertionError("Selection read ground truth")
                return super().__getitem__(key)
        pool = NoGT(make_pool([[.1, .2, .9, .8, .7], [.9, .8, .2, .1, .3]]))
        before = {key: value.clone() for key, value in pool.items()}
        selected = select_conditional_swaps(pool, GeometricValue(), GATE,
                                           max_swaps=1, num_queries=2)
        self.assertEqual(tuple(selected.shape), (2, 2))
        self.assertTrue(torch.equal(selected, torch.tensor([[2, 1], [0, 1]])))
        for row in selected:
            self.assertEqual(len(row.unique()), 2)
        for key, value in before.items():
            torch.testing.assert_close(pool[key], value)


if __name__ == "__main__":
    unittest.main()
