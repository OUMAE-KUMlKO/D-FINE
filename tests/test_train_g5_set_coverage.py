"""Focused training checks for nearest/all-edge set coverage objectives."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from tools import train_g5_coverage_value as trainer


class SetCoverageTrainingTest(unittest.TestCase):
    def test_dataset_pads_gt_and_preserves_ignore_positives(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "cache").mkdir()
            (root / "coverage").mkdir()
            boxes = np.array([[.5, .5, .4, .4], [.1, .1, .1, .1],
                              [.9, .9, .1, .1]], dtype=np.float32)
            gt = np.array([[.45, .5, .35, .4], [.55, .5, .35, .4]], dtype=np.float32)
            for index, count in enumerate((2, 1, 0)):
                np.savez(root / "cache" / f"{index}.npz", state=np.zeros((3, 32), np.float32),
                         boxes=boxes, logits=np.zeros((3, 2), np.float32),
                         exists_logits=np.zeros(3, np.float32),
                         neighbor_indices=np.zeros((3, 1), np.int64),
                         neighbor_valid=np.ones((3, 1), bool), gt_boxes=gt[:count])
                np.savez(root / "coverage" / f"{index}.npz", ignored_overlap=np.array([True, True, False]))
            for definition in ("nearest_utility", "union_utility"):
                dataset = trainer.CoverageCache(root, root / "unused", [0, 1, 2],
                    coverage_labels_root=root / "coverage", coverage_target=definition)
                sample = dataset[0]
                self.assertEqual(sample["loss_valid"].tolist(), [True, False, True])
                self.assertEqual(int((sample["coverage_utility"][0] >= 1).sum()),
                                 1 if definition == "nearest_utility" else 2)
                self.assertEqual(int((sample["union_utility"][0] >= 1).sum()), 2)
                batch = trainer.coverage_collate([dataset[index] for index in range(3)])
                self.assertEqual(batch["coverage_utility"].shape, (3, 3, 2))
                self.assertEqual(float(batch["coverage_utility"][1, :, 1].sum()), 0.)
                self.assertEqual(float(batch["coverage_utility"][2].sum()), 0.)
                self.assertEqual(batch["loss_valid"][2].tolist(), [False, False, True])
            with self.assertRaisesRegex(ValueError, "coverage.labels.root"):
                trainer.CoverageCache(root, root / "unused", [0], coverage_target="union_utility")

    def test_gain_groups_use_rounded_primary_coverage(self):
        prediction = torch.zeros(4, requires_grad=True)
        target = torch.tensor([1.002, .003, -.004, -1.001])
        valid = torch.ones(4, dtype=torch.bool)
        loss = trainer.balanced_gain_loss(prediction, target, valid, group_target=target.round())
        element = torch.nn.functional.smooth_l1_loss(prediction, target, beta=.1, reduction="none")
        expected = (element[0] + element[1:3].mean() + element[3]) / 3
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(prediction.grad).all()))

    def test_novel_sampling_uses_all_utility_edges(self):
        torch.manual_seed(0)
        scores = torch.arange(50, 0, -1).float()[None]
        selected = torch.zeros(1, 50, dtype=torch.bool)
        selected[:, :8] = True
        owner = torch.zeros(1, 50, dtype=torch.long)
        utility = torch.zeros(1, 50, 9)
        utility[:, :, 0] = 1
        utility[0, torch.arange(40, 48), torch.arange(1, 9)] = 1
        old, old_valid, new, new_valid = trainer.sample_exchange_proposals(
            scores, selected, selected, owner, utility=utility)
        self.assertEqual(int(old_valid.sum()), 8)
        self.assertEqual(len(new[new_valid].unique()), 32)
        self.assertTrue(set(range(40, 48)).issubset(set(new[new_valid].tolist())))

    def test_actual_pair_loss_updates_only_head_and_handles_multi_gt(self):
        from tools.analysis.g5_set_coverage import SetCoverageValueHead

        torch.manual_seed(0)
        raw = {"state": torch.randn(1, 5, 32, requires_grad=True),
               "boxes": torch.ones(1, 5, 4), "logits": torch.ones(1, 5, 2),
               "exists_logits": torch.ones(1, 5),
               "neighbor_indices": torch.tensor([[[1], [0], [0], [0], [0]]]),
               "neighbor_valid": torch.ones(1, 5, 1, dtype=torch.bool)}
        pool = trainer.detached_pool(raw, "cpu")
        pool.update(effective_relation=torch.ones(1, 5, 1), pair_iou=torch.ones(1, 5, 1))
        selected = torch.tensor([[True, True, False, False, False]])
        owner = torch.tensor([[0, 0, 0, -1, 1]])
        utility = torch.tensor([[[1., 0., 0.], [1., 0., 0.], [1., 1., 1.],
                                 [0., 0., 0.], [0., 1., 0.]]], requires_grad=True)
        valid = torch.tensor([[True, True, True, False, True]])
        head = SetCoverageValueHead()
        prediction, target, valid_pairs, loss = trainer.training_batch(
            head, pool, selected, owner, valid, utility=utility)
        self.assertEqual(sum(p.numel() for p in head.parameters()), 1153)
        self.assertEqual(int(valid_pairs.sum()), 4)
        self.assertEqual(sorted(target[valid_pairs].tolist()), [1., 1., 2., 2.])
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertFalse(target.requires_grad)
        optimizer = torch.optim.AdamW(head.parameters(), lr=.001)
        before = [parameter.detach().clone() for parameter in head.parameters()]
        loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in head.parameters()), 0.)
        self.assertIsNone(raw["state"].grad)
        self.assertIsNone(utility.grad)
        optimizer.step()
        self.assertTrue(any(not torch.equal(p, old) for p, old in zip(head.parameters(), before)))

    def test_new_modes_calibrate_against_union_without_gt_in_selector(self):
        from tools.analysis.g5_set_coverage import SetCoverageValueHead

        batch = {"state": torch.zeros(1, 3, 32), "boxes": torch.zeros(1, 3, 4),
                 "logits": torch.zeros(1, 3, 2), "exists_logits": torch.zeros(1, 3),
                 "neighbor_indices": torch.zeros(1, 3, 1, dtype=torch.long),
                 "neighbor_valid": torch.ones(1, 3, 1, dtype=torch.bool),
                 "coverage_owner": torch.tensor([[0, 0, 2]]),
                 "coverage_utility": torch.tensor([[[1., 0., 0.], [1., 0., 0.], [0., 0., 1.]]]),
                 "union_utility": torch.tensor([[[1., 1., 0.], [1., 0., 0.], [0., 0., 1.]]])}
        core = trainer._core()
        def select(pool, *args, **kwargs):
            self.assertFalse(any(key in pool for key in ("coverage_owner", "coverage_utility", "union_utility")))
            return torch.tensor([[0, 2]])
        with mock.patch.object(core, "prepare_coverage_pool", side_effect=lambda pool, *args: pool), \
             mock.patch.object(core, "select_coverage_swaps", side_effect=select):
            result = trainer.calibrate_policy(SetCoverageValueHead(), [batch], None, None, "cpu",
                                              num_queries=2, coverage_target="nearest_utility")
        self.assertEqual(result["best_raw_trial"]["original_covered"], 2)
        self.assertEqual(result["best_raw_trial"]["selected_covered"], 3)


if __name__ == "__main__":
    unittest.main()
