"""Local checks for direct geometric-coverage exchange supervision."""

import unittest
from unittest import mock
from pathlib import Path
import tempfile

import numpy as np
import torch


class CoverageValueTrainingTest(unittest.TestCase):
    def test_coverage_sidecar_mask_preserves_gt_positives_and_default_mask(self):
        from tools.train_g5_coverage_value import CoverageCache, direct_marginal_loss
        from tools.analysis.g5_coverage_value import coverage_values

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("cache", "relation", "coverage"):
                (root / name).mkdir()
            boxes = np.array([[.1, .1, .1, .1], [.2, .2, .1, .1],
                              [.8, .8, .1, .1], [.3, .3, .1, .1]], dtype=np.float32)
            np.savez(root / "cache/7.npz", state=np.zeros((4, 32), dtype=np.float32),
                     boxes=boxes, logits=np.zeros((4, 2), dtype=np.float32),
                     exists_logits=np.zeros(4, dtype=np.float32),
                     neighbor_indices=np.zeros((4, 1), dtype=np.int64),
                     neighbor_valid=np.ones((4, 1), dtype=bool), gt_boxes=boxes[2:3])
            np.savez(root / "relation/7.npz", relation_owner=np.array([-2, -2, -2, -1]))
            np.savez(root / "coverage/7.npz", ignored_overlap=np.array([False, True, True, False]))
            original = CoverageCache(root, root / "relation", [7])[0]
            sample = CoverageCache(root, root / "relation", [7],
                                   coverage_labels_root=root / "coverage")[0]
            self.assertEqual(original["loss_valid"].tolist(), [False, False, True, True])
            self.assertEqual(sample["loss_valid"].tolist(), [True, False, True, True])
            self.assertEqual(sample["coverage_owner"].tolist(), [-1, -1, 0, -1])
            target = coverage_values(sample["coverage_owner"][None], torch.zeros(1, 4, dtype=torch.bool))
            logits = torch.zeros(1, 4, requires_grad=True)
            direct_marginal_loss(logits, target, sample["loss_valid"][None]).backward()
            self.assertGreater(float(logits.grad[0, 0]), 0.)
            self.assertEqual(float(logits.grad[0, 1]), 0.)
            self.assertLess(float(logits.grad[0, 2]), 0.)
            np.savez(root / "coverage/7.npz", ignored_overlap=np.zeros((4, 1), dtype=bool))
            with self.assertRaisesRegex(ValueError, "ignored_overlap.*shape"):
                CoverageCache(root, root / "relation", [7], coverage_labels_root=root / "coverage")[0]

    def test_direct_loss_corrects_equal_high_zero_targets_and_ignores_unknown(self):
        from tools.train_g5_coverage_value import direct_marginal_loss

        logits = torch.tensor([4., 4., 4.], requires_grad=True)
        target = torch.tensor([0., 0., 1.])
        valid = torch.tensor([True, True, False])
        loss = direct_marginal_loss(logits, target, valid)
        self.assertAlmostEqual(float(loss), float(torch.nn.functional.softplus(torch.tensor(4.))), places=6)
        loss.backward()
        self.assertTrue(bool((logits.grad[:2] > 0).all()))
        self.assertEqual(float(logits.grad[2]), 0.)

    def test_training_batch_defaults_to_original_pair_objective(self):
        from tools.train_g5_coverage_value import training_batch, balanced_gain_loss

        prediction = torch.tensor([.2, -.3], requires_grad=True)
        target = torch.tensor([1., 0.])
        valid = torch.tensor([True, True])
        with mock.patch("tools.train_g5_coverage_value.exchange_batch",
                        return_value=(prediction, target, valid)) as exchange:
            got_prediction, got_target, got_valid, loss = training_batch(None, None, None, None, None)
        exchange.assert_called_once_with(None, None, None, None, None)
        self.assertIs(got_prediction, prediction)
        self.assertIs(got_target, target)
        self.assertIs(got_valid, valid)
        torch.testing.assert_close(loss, balanced_gain_loss(prediction, target, valid))

    def test_gain_loss_balances_three_signs_and_excludes_unknown(self):
        from tools.train_g5_coverage_value import balanced_gain_loss

        prediction = torch.tensor([0., 0., 0., .9], requires_grad=True)
        target = torch.tensor([1., 0., -1., 1.])
        valid = torch.tensor([True, True, True, False])
        loss = balanced_gain_loss(prediction, target, valid)
        self.assertAlmostEqual(float(loss), 1.9 / 3, places=6)
        loss.backward()
        self.assertEqual(float(prediction.grad[-1]), 0.)
        self.assertAlmostEqual(float(prediction.grad[0]), -1 / 3, places=6)
        self.assertAlmostEqual(float(prediction.grad[2]), 1 / 3, places=6)
        empty = balanced_gain_loss(prediction, target, torch.zeros_like(valid))
        self.assertEqual(float(empty), 0.)

    def test_policy_uses_net_then_loss_then_swaps_and_keeps_raw_zero_margin(self):
        from tools.train_g5_coverage_value import choose_policy

        trials = [dict(margin=0., net=3, lost=2, gained=5, swaps=8),
                  dict(margin=.1, net=3, lost=1, gained=4, swaps=7),
                  dict(margin=.2, net=3, lost=1, gained=4, swaps=5)]
        result = choose_policy(trials)
        self.assertTrue(result["policy"]["enabled"])
        self.assertEqual(result["policy"]["margin"], .2)
        self.assertEqual(result["raw_margin_zero"], trials[0])
        fallback = choose_policy([dict(margin=0., net=-1, lost=2, gained=1, swaps=8)])
        self.assertFalse(fallback["policy"]["enabled"])
        self.assertEqual(fallback["raw_margin_zero"]["net"], -1)

    def test_proposals_mix_novel_gt_candidates_without_duplicate_indices(self):
        from tools.train_g5_coverage_value import sample_exchange_proposals

        torch.manual_seed(0)
        scores = torch.arange(50, 0, -1).float()[None]
        selected = torch.zeros(1, 50, dtype=torch.bool)
        selected[:, :8] = True
        owners = torch.full((1, 50), -1, dtype=torch.long)
        owners[:, :8] = 0
        owners[0, 40:48] = torch.arange(1, 9)
        old, old_valid, new, new_valid = sample_exchange_proposals(scores, selected, selected, owners)
        self.assertEqual(old_valid.sum().item(), 8)
        self.assertEqual(new_valid.sum().item(), 32)
        self.assertEqual(len(torch.unique(old[old_valid])), 8)
        self.assertEqual(len(torch.unique(new[new_valid])), 32)
        self.assertTrue(set(range(40, 48)).issubset(set(new[new_valid].tolist())))
        self.assertTrue(bool((new[new_valid] >= 8).all()))


if __name__ == "__main__":
    unittest.main()
