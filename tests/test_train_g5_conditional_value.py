"""Training-side checks for calibrated, detached conditional-value learning."""

from pathlib import Path
import json
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch


class ConditionalValueTrainingTest(unittest.TestCase):
    def cache(self, existence):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / "cache").mkdir()
        existence = np.asarray(existence, dtype=np.float32)
        np.savez(root / "cache/1.npz", owner=np.array([0, 0, -1, -2]),
                 neighbor_indices=np.array([[1], [2], [0], [0]]),
                 neighbor_valid=np.ones((4, 1), dtype=bool),
                 relation_logits=np.full((4, 1), 5, dtype=np.float32),
                 exists_logits=np.log(existence / (1 - existence)),
                 logits=np.full((4, 10), 3, dtype=np.float32))
        return root

    def test_background_edges_are_negative_and_ambiguity_is_excluded(self):
        from tools.train_g5_conditional_value import calibrate_gate

        gate, report = calibrate_gate(self.cache([.99] * 4), [1], min_edges=1)
        self.assertFalse(gate["enabled"])
        self.assertEqual(report["eligible_edge_count"], 3)
        self.assertEqual(report["ambiguous_edge_count"], 1)
        self.assertEqual(len(report["trials"]), 36)
        for trial in report["trials"]:
            self.assertEqual(trial["true_positive_count"], 1)
            self.assertEqual(trial["false_positive_count"], 2)
            self.assertAlmostEqual(trial["precision"], 1 / 3)

    def test_calibration_selects_trusted_foreground_without_reading_fit(self):
        from tools.train_g5_conditional_value import calibrate_gate

        gate, report = calibrate_gate(self.cache([.99, .99, .01, .99]), [1], min_edges=1)
        self.assertTrue(gate["enabled"])
        self.assertEqual(gate["exists_threshold"], .25)
        self.assertEqual(gate["class_threshold"], .02)
        self.assertEqual(gate["relation_threshold"], .5)
        self.assertEqual(report["selected_trial"]["precision"], 1)

    def test_balanced_loss_ignores_ambiguity_and_pool_inputs_are_detached(self):
        from tools.train_g5_conditional_value import balanced_value_loss, detached_pool

        prediction = torch.tensor([[.4, .1, .9]], requires_grad=True)
        target = torch.tensor([[.6, 0., 0.]])
        owner = torch.tensor([[0, -1, -2]])
        loss = balanced_value_loss(prediction, target, owner)
        self.assertAlmostEqual(float(loss), (.175 + .075) / 2, places=6)
        loss.backward()
        self.assertEqual(float(prediction.grad[0, 2]), 0)
        pool = detached_pool({"state": prediction}, "cpu", fields=("state",))
        self.assertFalse(pool["state"].requires_grad)
        torch.testing.assert_close(pool["state"], prediction.detach())

    def test_disabled_relation_gate_stops_conditional_training(self):
        from tools.train_g5_conditional_value import train_head

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "gate.json").write_text(json.dumps({"enabled": False}))
            args = SimpleNamespace(output_dir=root, device="cpu")
            with self.assertRaisesRegex(RuntimeError, "disabled.*context"):
                train_head(args, {"fit_ids": [1], "calibration_ids": [2]})


if __name__ == "__main__":
    unittest.main()
