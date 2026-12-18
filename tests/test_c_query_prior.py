import unittest
import torch
from tools.evaluate_c_query_prior import hit_credit, rank_weights, features


class PriorTest(unittest.TestCase):
    def test_duplicate_and_precision(self):
        gt = torch.tensor([[0.4, 0.4, 0.2, 0.2]])
        box = torch.cat([torch.tensor([[0.4, 0.4, 0.125, 0.2]]), gt, gt])
        z = torch.tensor([[4.0, -2.0], [3.0, 0.0], [0.0, 4.0]])
        y = hit_credit(box, z, gt, torch.tensor([0]))
        self.assertTrue(torch.allclose(y, torch.tensor([0.3, 0.7, 0.0])))
        self.assertTrue((hit_credit(box, z, gt[:0], torch.tensor([], dtype=torch.long)) == 0).all())

    def test_scale_is_removed(self):
        w = rank_weights(torch.tensor([2.0, 3.0, -4.0]))
        self.assertTrue(torch.equal(w, torch.tensor([1.5, -2.0])))
        with self.assertRaises(ValueError):
            rank_weights(torch.tensor([-1.0, 2.0]))

    def test_feature_shape_and_missing_neighbours(self):
        pool = dict(
            boxes=torch.tensor([[[0.1, 0.1, 0.1, 0.1], [0.6, 0.6, 0.1, 0.1], [0.9, 0.8, 0.1, 0.1]]]),
            logits=torch.tensor([[[3.0, 2.0], [2.0, 1.0], [1.0, 2.0]]]),
            base_logits=torch.ones(1, 3, 2),
            ids=torch.tensor([[1, 2, 3]]),
            selected_local=torch.tensor([[0, 2]]),
            selected_boundary_evidence=torch.ones(1, 2, 4, 3, 32),
        )
        x = features(pool)
        self.assertEqual(x.shape[:2], (1, 2))
        self.assertTrue(torch.isfinite(x).all())
