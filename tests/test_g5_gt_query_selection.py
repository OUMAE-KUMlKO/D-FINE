"""GT-index replay preserves the reference exchange semantics and query pool."""

import ast
from pathlib import Path
import subprocess
import unittest

import numpy as np
import torch

from tools.analysis.g5_gt_query_selection import exchange_plans, select_gt_indices


def reference_exchange():
    """Load only the original NumPy function, without importing its model tree."""
    source = subprocess.check_output(
        ["git", "show", "413c0a9:tools/gt_query_selection.py"],
        cwd=Path(__file__).resolve().parents[1], text=True,
    )
    node = next(node for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name == "exchange_plans")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[node], type_ignores=[]),
                 "413c0a9:tools/gt_query_selection.py", "exec"), namespace)
    return namespace["exchange_plans"]


class GTQuerySelectionTest(unittest.TestCase):
    def test_each_exchange_maximizes_true_net_gain_and_stops_at_zero(self):
        quality = np.array([[1., 0., 0.], [1., 0., 0.],
                            [0., 1., 0.], [0., 0., 1.], [1., 0., 1.]])
        snapshots, trace = exchange_plans(quality, 2, (1, 2, 40))
        selected, available = np.arange(2), set(range(2, len(quality)))
        for step in trace:
            before = quality[selected].max(0).sum()
            possibilities = []
            for slot in np.flatnonzero(selected < 2):
                for added in available:
                    proposal = selected.copy()
                    proposal[slot] = added
                    possibilities.append(quality[proposal].max(0).sum() - before)
            self.assertEqual(step["gain"], max(possibilities))
            self.assertGreater(step["gain"], 0.)
            selected[selected == step["removed"]] = step["added"]
            available.remove(step["added"])
            self.assertEqual(quality[selected].max(0).sum() - before, step["gain"])
            self.assertLess(step["removed"], 2)
        self.assertEqual(len(trace), 2)
        np.testing.assert_array_equal(snapshots[40], [4, 2])
        self.assertEqual(len(set(snapshots[40])), 2)

    def test_equal_gains_remove_later_native_slot_and_add_earlier_pool_candidate(self):
        quality = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        snapshots, trace = exchange_plans(quality, 2)
        np.testing.assert_array_equal(snapshots[40], [0, 2])
        self.assertEqual(trace, [{"step": 1, "removed": 1, "added": 2, "gain": 1.}])

    def test_exchange_snapshots_and_trace_match_original_function_exactly(self):
        original = reference_exchange()
        random = np.random.default_rng(17)
        matrices = [random.random((19, 7)), random.integers(0, 3, (19, 7)),
                    np.zeros((19, 0)), np.zeros((19, 4))]
        for quality in matrices:
            for count in (1, 5, 19):
                with self.subTest(count=count, shape=quality.shape):
                    actual, trace = exchange_plans(quality, count)
                    expected, expected_trace = original(quality, count)
                    self.assertEqual(trace, expected_trace)
                    self.assertEqual(actual.keys(), expected.keys())
                    for budget in actual:
                        np.testing.assert_array_equal(actual[budget], expected[budget])

    def test_empty_gt_or_zero_budget_preserves_native_prefix(self):
        boxes = torch.tensor([[.2, .2, .1, .1], [.2, .2, .1, .1], [.8, .8, .1, .1]])
        logits = torch.zeros(3, 2)
        empty = select_gt_indices(boxes, logits, torch.empty(0, 4), torch.empty(0, dtype=torch.long),
                                  class_aware=True, num_queries=2)
        zero = select_gt_indices(boxes, logits, boxes[2:], torch.zeros(1, dtype=torch.long),
                                 class_aware=False, num_queries=2, max_exchanges=0)
        torch.testing.assert_close(empty, torch.tensor([0, 1]))
        torch.testing.assert_close(zero, torch.tensor([0, 1]))
        self.assertEqual(empty.device, boxes.device)
        self.assertEqual(empty.dtype, torch.long)

    def test_one_candidate_can_cover_two_gt_without_nearest_owner_restriction(self):
        gt = torch.tensor([[.4, .5, .4, .4], [.6, .5, .4, .4]])
        boxes = torch.cat((gt[:1], torch.tensor([[.5, .5, .6, .4]])))
        selected = select_gt_indices(boxes, torch.zeros(2, 1), gt, torch.zeros(2, dtype=torch.long),
                                     class_aware=False, num_queries=1)
        torch.testing.assert_close(selected, torch.tensor([1]))

    def test_class_gate_is_the_only_difference_and_inputs_are_unchanged(self):
        gt = torch.tensor([[.25, .25, .2, .2], [.75, .75, .2, .2]])
        boxes = torch.stack((gt[0], gt[0], gt[1], torch.tensor([.75, .75, .3, .2])))
        logits = torch.tensor([[4., 0.], [4., 0.], [4., 0.], [0., 4.]])
        labels = torch.tensor([0, 1])
        originals = [value.clone() for value in (boxes, logits, gt, labels)]
        geometry = select_gt_indices(boxes, logits, gt, labels, class_aware=False,
                                     num_queries=2, max_exchanges=1)
        joint = select_gt_indices(boxes, logits, gt, labels, class_aware=True,
                                  num_queries=2, max_exchanges=1)
        torch.testing.assert_close(geometry, torch.tensor([0, 2]))
        torch.testing.assert_close(joint, torch.tensor([0, 3]))
        for value, original in zip((boxes, logits, gt, labels), originals):
            torch.testing.assert_close(value, original)

    def test_continuous_quality_improves_even_when_threshold_coverage_is_unchanged(self):
        gt = torch.tensor([[.5, .5, .2, .2]])
        boxes = torch.tensor([[.5, .5, .3, .2], [.5, .5, .2, .2]])
        selected = select_gt_indices(boxes, torch.zeros(2, 1), gt, torch.zeros(1, dtype=torch.long),
                                     class_aware=True, num_queries=1)
        torch.testing.assert_close(selected, torch.tensor([1]))


if __name__ == "__main__":
    unittest.main()
