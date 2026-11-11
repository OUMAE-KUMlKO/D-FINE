"""Small examples specifying set-dependent, directed relation soft selection."""

import unittest

import torch

from tools.analysis.g5_relation_soft_selection import (
    replace_frontend_selection,
    select_relation_soft,
)


class RelationSoftSelectionTest(unittest.TestCase):
    def test_zero_strength_preserves_stable_ranking_and_inputs(self):
        score = torch.tensor([[1., 3., 3., -2.], [-1., -1., -2., -3.]], requires_grad=True)
        relation = torch.full((2, 4, 1), 10., requires_grad=True)
        neighbors = torch.zeros((2, 4, 1), dtype=torch.long)
        valid = torch.ones_like(neighbors, dtype=torch.bool)
        original_score = score.detach().clone()
        selected = select_relation_soft(score, relation, neighbors, valid, 0., 3)
        self.assertTrue(torch.equal(selected, torch.tensor([[1, 2, 0], [0, 1, 2]])))
        self.assertTrue(torch.equal(selected, score.argsort(descending=True, stable=True)[:, :3]))
        self.assertTrue(torch.equal(score, original_score))
        self.assertTrue(score.requires_grad and relation.requires_grad)

    def test_duplicate_is_delayed_but_never_hard_deleted(self):
        score = torch.tensor([[3., 2.9, 2.5]])
        relation = torch.full((1, 3, 1), 10.)
        neighbors = torch.tensor([[[1], [0], [0]]])
        valid = torch.tensor([[[True], [True], [False]]])
        selected = select_relation_soft(score, relation, neighbors, valid, 1., 3)
        self.assertTrue(torch.equal(selected, torch.tensor([[0, 2, 1]])))

    def test_directed_edges_and_invalid_padding_are_respected(self):
        score = torch.tensor([[3., 2.9, 2.8, 2.7]])
        relation = torch.full((1, 4, 1), 10.)
        # 0->1 must not penalize 1 after choosing 0; only 2->0 is effective.
        neighbors = torch.tensor([[[1], [3], [0], [0]]])
        valid = torch.tensor([[[True], [True], [True], [False]]])
        selected = select_relation_soft(score, relation, neighbors, valid, 1., 4)
        self.assertTrue(torch.equal(selected, torch.tensor([[0, 1, 3, 2]])))

    def test_penalty_is_max_not_sum_and_batches_remain_unique(self):
        score = torch.tensor([[4., 3.9, 2., 1.3], [-1., -1., -1., -2.]])
        relation = torch.zeros((2, 4, 2))  # Every valid edge has probability 0.5.
        neighbors = torch.tensor([[[0, 0], [0, 0], [0, 1], [0, 0]],
                                  [[0, 0], [0, 0], [0, 0], [0, 0]]])
        valid = torch.zeros_like(neighbors, dtype=torch.bool)
        valid[0, 2] = True
        selected = select_relation_soft(score, relation, neighbors, valid, 1., 4)
        self.assertTrue(torch.equal(selected, torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])))
        for row in selected:
            self.assertEqual(len(torch.unique(row)), 4)

    def test_frontend_replacement_gathers_all_outputs_without_mutating_input(self):
        memory = torch.arange(12.).reshape(1, 3, 4).requires_grad_()
        boxes_unact = (memory + 20)
        logits = torch.arange(6.).reshape(1, 3, 2).requires_grad_()
        old_selected = torch.tensor([[0, 1]])
        pool = {"memory": memory, "coarse_unact": boxes_unact, "boxes": boxes_unact.sigmoid(),
                "logits": logits, "selected_local": old_selected,
                "delta_content": torch.zeros(1, 2, 4), "delta_box": torch.zeros(1, 2, 4)}
        original = {"pool": pool, "content": memory[:, :2].detach(),
                    "boxes_unact": boxes_unact[:, :2].detach(),
                    "enc_logits": logits[:, :2], "enc_boxes": pool["boxes"][:, :2]}
        selected = torch.tensor([[2, 0]])
        result = replace_frontend_selection(original, selected)
        self.assertIsNot(result, original)
        self.assertIsNot(result["pool"], pool)
        self.assertTrue(torch.equal(pool["selected_local"], old_selected))
        self.assertTrue(torch.equal(result["pool"]["selected_local"], selected))
        self.assertTrue(torch.equal(result["content"], memory[:, [2, 0]]))
        self.assertTrue(torch.equal(result["boxes_unact"], boxes_unact[:, [2, 0]]))
        self.assertTrue(torch.equal(result["enc_logits"], logits[:, [2, 0]]))
        self.assertTrue(torch.equal(result["enc_boxes"], pool["boxes"][:, [2, 0]]))
        self.assertFalse(result["content"].requires_grad)
        self.assertFalse(result["boxes_unact"].requires_grad)
        self.assertTrue(result["enc_logits"].requires_grad)
        self.assertEqual(torch.count_nonzero(result["pool"]["delta_content"]).item(), 0)
        self.assertEqual(torch.count_nonzero(result["pool"]["delta_box"]).item(), 0)


if __name__ == "__main__":
    unittest.main()
