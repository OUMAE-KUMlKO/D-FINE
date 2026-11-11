import unittest

import numpy as np
import torch

from tools.train_g5_relation_probe import (
    balanced_relation_loss, calibrate_threshold, edge_groups, detached_pool, ranking_metrics,
)


class RelationProbeTrainingTest(unittest.TestCase):
    def test_background_and_unknown_masks_differ_from_old_supervision(self):
        owner = torch.tensor([[0, 0, 1, -1, -2]])
        neighbors = torch.tensor([[[1], [2], [3], [0], [0]]])
        valid = torch.ones_like(neighbors, dtype=torch.bool)
        self.assertEqual(edge_groups(owner, neighbors, valid, revised=True).flatten().tolist(), [0, 1, 2, 2, -1])
        self.assertEqual(edge_groups(owner, neighbors, valid, revised=False).flatten().tolist(), [0, 1, -1, -1, -1])
        loss_logits = torch.zeros(1, 5, 1, requires_grad=True)
        loss = balanced_relation_loss(loss_logits, owner, neighbors, valid, revised=True, num_queries=2)
        loss.backward()
        self.assertLess(loss_logits.grad[0, 0, 0], 0)
        self.assertGreater(loss_logits.grad[0, 2, 0], 0)
        self.assertEqual(loss_logits.grad[0, 4, 0], 0)

    def test_threshold_and_pr_ap_keep_equal_scores_together(self):
        scores = np.array([.9, .9, .8, .1], dtype=np.float32)
        labels = np.array([True, False, True, False])
        gate, details = calibrate_threshold(scores, labels, min_precision=.95, min_edges=1)
        self.assertFalse(gate["enabled"])
        self.assertEqual(details["recall"], 0)
        self.assertAlmostEqual(ranking_metrics(scores, labels)["average_precision"], 7 / 12)
        gate, details = calibrate_threshold(np.array([.99, .98, .4]), np.array([True, True, False]), min_edges=2)
        self.assertTrue(gate["enabled"])
        self.assertEqual(details["true_positive_count"], 2)
        self.assertAlmostEqual(gate["relation_threshold"], .98)

    def test_detached_inputs_and_absent_groups_remain_finite(self):
        source = {"state": torch.ones(1, 2, 32, requires_grad=True)}
        pool = detached_pool(source, "cpu", fields=("state",))
        self.assertFalse(pool["state"].requires_grad)
        logits = torch.zeros(1, 2, 1, requires_grad=True)
        owners = torch.tensor([[-2, -2]])
        neighbors = torch.tensor([[[1], [0]]])
        loss = balanced_relation_loss(logits, owners, neighbors, torch.ones_like(neighbors, dtype=torch.bool), True)
        self.assertEqual(float(loss), 0)
        loss.backward()
        self.assertEqual(int(torch.count_nonzero(logits.grad)), 0)


if __name__ == "__main__":
    unittest.main()
