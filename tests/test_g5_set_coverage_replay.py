import unittest

import torch

from tools import evaluate_boundary_query_selection as replay
from tools.analysis.g5_coverage_value import CoverageValueHead


class SetCoverageReplayTest(unittest.TestCase):
    def test_checkpoint_activation_preserves_count_values_above_one(self):
        original = CoverageValueHead()
        with torch.no_grad():
            for parameter in original.parameters():
                parameter.zero_()
            original.net[-1].bias.fill_(2.)
        checkpoint = {"state_dict": original.state_dict(),
                      "protocol": {"score_activation": "softplus", "coverage_target": "union_utility"}}
        head = replay.coverage_head_from_checkpoint(checkpoint, "cpu")
        value = head(torch.zeros(1, 3, 34))
        torch.testing.assert_close(value, torch.full((1, 3), float(torch.nn.functional.softplus(torch.tensor(2.)))))
        self.assertTrue(bool((value > 1).all()))
        self.assertEqual(sum(p.numel() for p in head.parameters()), 1153)
        legacy = replay.coverage_head_from_checkpoint({"state_dict": original.state_dict()}, "cpu")
        torch.testing.assert_close(legacy(torch.zeros(1, 3, 34)), original(torch.zeros(1, 3, 34)))


if __name__ == "__main__":
    unittest.main()
