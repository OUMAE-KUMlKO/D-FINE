"""Small CPU-only checks for the frozen pool information diagnostic."""

import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
if importlib.util.find_spec("query_pool_information") is not None:
    import query_pool_information as metrics
else:
    metrics = None


def record(boxes=None, selected=(0,), gt_boxes=None, gt_labels=None):
    boxes = np.asarray(boxes if boxes is not None else [[0.3, 0.3, 0.4, 0.4]], dtype=np.float32)
    selected = np.asarray(selected, dtype=np.int64)
    gt_boxes = np.asarray(gt_boxes if gt_boxes is not None else [[0.1, 0.1, 0.5, 0.5]], dtype=np.float32).reshape(-1, 4)
    n = len(boxes)
    return {
        "image_id": 1,
        "pool_boxes": boxes,
        "pool_logits": np.tile([2.0, -1.0], (n, 1)),
        "base_logits": np.tile([2.0, -1.0], (n, 1)),
        "memory": np.tile([1.0, -1.0, 2.0, -2.0], (n, 1)),
        "selected_indices": selected,
        "gt_boxes": gt_boxes,
        "gt_labels": np.asarray(gt_labels if gt_labels is not None else [0] * len(gt_boxes)),
        "gt_area": np.full(len(gt_boxes), 100.0),
        "final_boxes": boxes[selected].copy(),
        "final_logits": np.tile([2.0, -1.0], (len(selected), 1)),
        "input_hw": (100, 100),
    }


class PoolInformationTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(metrics, "query_pool_information is not implemented")

    def test_support_excludes_every_selected_and_caps_stable_ties_at_eight(self):
        item = record([[0.3, 0.3, 0.4, 0.4]] * 13, selected=(0, 1))
        pair = metrics.analyze_image(item)["pair_rows"][0]
        self.assertEqual(pair["support_indices"], list(range(2, 10)))
        self.assertEqual(pair["support_count"], 8)
        self.assertEqual(pair["local_count"], 11)

    def test_empty_support_falls_back_and_has_separate_probe_denominator(self):
        item = record([[0.3, 0.3, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]])
        result = metrics.analyze_image(item)
        pair = result["pair_rows"][0]
        self.assertEqual(pair["support_count"], 0)
        self.assertIsNone(pair["same_gt_cosine_mean"])
        self.assertEqual(pair["mixed_gt_margin"], pair["base_before_gt_margin"])
        summary = metrics.summarize_images([result])["pair_groups"]["all"]["all"]
        self.assertEqual(summary["probes"]["actual_all_pairs"]["n"], 1)
        self.assertEqual(summary["probes"]["actual_with_support"]["n"], 0)
        self.assertIsNone(summary["probes"]["oracle_with_support"]["after_top1_rate"])

    def test_eight_pixel_floor_and_no_class_filter(self):
        item = record([[0.3, 0.3, 0.01, 0.01], [0.36, 0.3, 0.01, 0.01], [0.39, 0.3, 0.01, 0.01]])
        item["pool_logits"][1] = [-1, 2]
        pair = metrics.analyze_image(item)["pair_rows"][0]
        self.assertEqual(pair["support_indices"], [1])

    def test_max_iou_assignment_does_not_duplicate_candidate_ownership(self):
        item = record(
            [[0.3, 0.3, 0.4, 0.4], [0.32, 0.3, 0.4, 0.4]],
            gt_boxes=[[0.1, 0.1, 0.5, 0.5], [0.12, 0.1, 0.52, 0.5]],
        )
        item["memory"][1] *= -1
        result = metrics.analyze_image(item)
        self.assertEqual([r["selected_reliable_count"] for r in result["gt_rows"]], [1, 0])
        self.assertEqual([r["unselected_reliable_count"] for r in result["gt_rows"]], [0, 1])
        pair = result["pair_rows"][0]
        self.assertEqual(pair["same_gt_geometry_count"], 0)
        self.assertEqual(pair["other_gt_geometry_count"], 1)
        self.assertAlmostEqual(pair["other_gt_cosine_mean"], -1)

    def test_hungarian_pairing_keeps_independent_all_gt_denominator(self):
        item = record(
            [[0.3, 0.2, 0.4, 0.4], [0.2, 0.2, 0.4, 0.4]], selected=(0, 1),
            gt_boxes=[[0, 0, 0.4, 0.4], [0.2, 0, 0.6, 0.4], [0.8, 0.8, 1, 1]],
        )
        item["gt_area"] = np.array([2000, 100, 100])
        result = metrics.analyze_image(item)
        self.assertEqual([(r["query_index"], r["gt_index"]) for r in result["pair_rows"]], [(0, 1), (1, 0)])
        self.assertFalse(result["gt_rows"][2]["paired"])
        summary = metrics.summarize_images([result])
        self.assertEqual(summary["pair_groups"]["all"]["all"]["n"], 2)
        self.assertEqual(summary["gt_groups"]["all"]["all"]["n"], 3)
        self.assertEqual(summary["gt_groups"]["small"]["lt_0_3"]["n"], 1)

    def test_top8_local_and_unselected_upper_bound_are_separate(self):
        item = record([[0.3, 0.3, 0.4, 0.4]] * 10)
        item["pool_logits"][1:9] = [-1, 2]
        pair = metrics.analyze_image(item)["pair_rows"][0]
        self.assertEqual(pair["same_gt_reliable_count"], 0)
        self.assertTrue(pair["local_has_reliable_same_gt"])
        self.assertTrue(pair["all_unselected_has_reliable_same_gt"])
        self.assertEqual(pair["oracle_support_count"], 0)
        remote = record([[0.8, 0.8, 0.1, 0.1], [0.3, 0.3, 0.4, 0.4]])
        pair = metrics.analyze_image(remote)["pair_rows"][0]
        self.assertFalse(pair["local_has_reliable_same_gt"])
        self.assertTrue(pair["all_unselected_has_reliable_same_gt"])

    def test_linear_logit_mix_equals_real_linear_head_and_oracle_is_separate(self):
        item = record([[0.35, 0.3, 0.4, 0.4], [0.3, 0.3, 0.4, 0.4], [0.31, 0.3, 0.4, 0.4]])
        item["memory"] = np.array([[1, 2, 3, -1], [-2, 1, 0, 3], [4, -1, 2, 0]], dtype=np.float32)
        weight = np.array([[0.5, -2, 1, 3], [2, 1, -1, -2]], dtype=np.float32)
        bias = np.array([0.7, -0.2], dtype=np.float32)
        item["base_logits"] = item["memory"] @ weight.T + bias
        item["pool_logits"][2] = [-1, 2]
        pair = metrics.analyze_image(item)["pair_rows"][0]
        mixed = (0.75 * item["memory"][0] + 0.25 * item["memory"][1:].mean(0)) @ weight.T + bias
        oracle = (0.75 * item["memory"][0] + 0.25 * item["memory"][1]) @ weight.T + bias
        self.assertAlmostEqual(pair["mixed_gt_margin"], float(mixed[0] - mixed[1]), places=5)
        self.assertEqual(pair["mixed_top1_correct"], bool(mixed.argmax() == 0))
        self.assertAlmostEqual(pair["oracle_gt_margin"], float(oracle[0] - oracle[1]), places=5)
        self.assertEqual(pair["oracle_support_count"], 1)
        self.assertTrue(pair["top8_reliable_iou_gain_ge_0_05"])
        self.assertTrue(pair["oracle_diagnostic_only"])

    def test_candidate_quality_is_count_weighted_and_empty_gt_is_excluded(self):
        first = record([[0.3, 0.3, 0.4, 0.4]] * 3)
        first["pool_logits"][:] = 0
        second = record([[0.3, 0.3, 0.4, 0.4]] * 2, gt_boxes=[])
        second["image_id"] = 2
        second["pool_logits"][:] = np.log(3)
        a, b = metrics.analyze_image(first), metrics.analyze_image(second)
        self.assertEqual(b["pair_rows"], [])
        self.assertEqual(b["gt_rows"], [])
        self.assertIsNone(b["candidate_quality"]["unselected"]["best_gt_iou_mean"])
        summary = metrics.summarize_images([a, b])
        quality = summary["candidate_quality"]["unselected"]
        self.assertEqual(quality["n"], 3)
        self.assertAlmostEqual(quality["c_score_mean"], (0.5 + 0.5 + 0.75) / 3)
        self.assertEqual(quality["best_gt_iou_n"], 2)
        self.assertAlmostEqual(quality["best_gt_iou_mean"], 1, places=6)
        json.dumps({"images": [a, b], "summary": summary}, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
