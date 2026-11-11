"""Contract tests for the frozen-feature relation head and reference-only gate."""

import unittest

import torch

from tools.analysis.g5_relation_probe import (
    RelationProbeHead, reference_trust, select_relation_probe,
)


def gate(enabled=True):
    return {"enabled": enabled, "relation_threshold": .75,
            "reference_exists_threshold": .5, "reference_class_threshold": .05}


class RelationProbeTest(unittest.TestCase):
    def test_head_reproduces_native_pair_features_and_masks_invalid_indices(self):
        torch.manual_seed(7)
        head = RelationProbeHead()
        state = torch.randn(2, 3, 32)
        boxes = torch.rand(2, 3, 4)
        neighbors = torch.tensor([[[1, -999], [2, 0], [0, 1]],
                                  [[2, 1], [0, 2], [1, 999]]])
        valid = torch.ones_like(neighbors, dtype=torch.bool)
        valid[0, 0, 1] = valid[1, 2, 1] = False
        pool = {"state": state, "boxes": boxes, "neighbor_indices": neighbors,
                "neighbor_valid": valid}
        actual = head(pool)
        safe = neighbors.masked_fill(~valid, 0)
        rows = torch.arange(2)[:, None, None]
        pair = torch.cat((state[:, :, None].expand(-1, -1, 2, -1),
                          state[rows, safe], boxes[rows, safe] - boxes[:, :, None]), -1)
        expected = head.net(pair).squeeze(-1).masked_fill(~valid, 0)
        self.assertEqual(sum(p.numel() for p in head.parameters()), 2241)
        self.assertTrue(torch.equal(actual, expected))
        actual.sum().backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in head.parameters()), 0)
        self.assertIsNone(state.grad)

    def test_low_score_candidate_can_be_penalized_using_trusted_reference(self):
        pool = {"score": torch.tensor([[3., 2.9, 2.3]]),
                "logits": torch.tensor([[[2.], [-20.], [2.]]]),
                "exists_logits": torch.tensor([[2., -20., 2.]]),
                "neighbor_indices": torch.tensor([[[1], [0], [0]]]),
                "neighbor_valid": torch.tensor([[[False], [True], [False]]])}
        relation = torch.logit(torch.full((1, 3, 1), .8))
        self.assertTrue(torch.equal(reference_trust(pool, gate()),
                                    torch.tensor([[True, False, True]])))
        # The 0.8 penalty must not be rescaled to (0.8-0.75)/(1-0.75)=0.2.
        self.assertTrue(torch.equal(select_relation_probe(pool, relation, gate(), num_queries=3),
                                    torch.tensor([[0, 2, 1]])))
        pool["exists_logits"][0, 0] = -20
        self.assertTrue(torch.equal(select_relation_probe(pool, relation, gate(), num_queries=3),
                                    torch.tensor([[0, 1, 2]])))

    def test_disabled_gate_preserves_stable_representative_topk(self):
        pool = {"score": torch.tensor([[1., 3., 3., -2.]]),
                "neighbor_indices": torch.zeros(1, 4, 1, dtype=torch.long),
                "neighbor_valid": torch.ones(1, 4, 1, dtype=torch.bool)}
        relation = torch.full((1, 4, 1), 20.)
        selected = select_relation_probe(pool, relation, gate(False), num_queries=3)
        self.assertTrue(torch.equal(selected, torch.tensor([[1, 2, 0]])))

    def test_selection_is_unique_preserves_scores_and_never_needs_gt(self):
        score = torch.arange(301, 0, -1).float()[None].expand(2, -1).clone()
        pool = {"score": score, "logits": torch.ones(2, 301, 10),
                "exists_logits": torch.ones(2, 301),
                "neighbor_indices": torch.zeros(2, 301, 1, dtype=torch.long),
                "neighbor_valid": torch.ones(2, 301, 1, dtype=torch.bool),
                "owner": object(), "quality": object()}
        relation = torch.full((2, 301, 1), 10., requires_grad=True)
        before = score.clone()
        selected = select_relation_probe(pool, relation, gate())
        self.assertEqual(tuple(selected.shape), (2, 300))
        self.assertTrue(torch.equal(score, before))
        self.assertTrue(relation.requires_grad)
        self.assertFalse(selected.requires_grad)
        for row in selected:
            self.assertEqual(len(torch.unique(row)), 300)


if __name__ == "__main__":
    unittest.main()
