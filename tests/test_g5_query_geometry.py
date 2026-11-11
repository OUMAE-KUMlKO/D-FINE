"""CPU-only checks for the G5 query geometry diagnostics."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "tools/analysis/g5_query_geometry.py"


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(MODULE_PATH.exists(), "G5 geometry implementation is not present yet")
        spec = importlib.util.spec_from_file_location("g5_query_geometry", MODULE_PATH)
        self.geometry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.geometry)

    def test_global_pool_uses_max_logit_and_excludes_invalid_candidates(self):
        logits = np.array([[1.0, 4.0], [8.0, 0.0], [3.0, 2.0], [6.0, 5.0]])
        selected = self.geometry.select_pool(
            logits, [True, False, True, True], [[1, 2], [1, 1], [1, 1]], 10
        )
        np.testing.assert_array_equal(selected, [3, 0, 2])

    def test_balanced_pool_keeps_top300_and_allocates_additional_slots(self):
        logits = np.arange(900, 0, -1, dtype=float)[:, None]
        selected = self.geometry.select_pool(
            logits, np.ones(900, dtype=bool), [[20, 30], [15, 16], [6, 10]], 600,
            policy="balanced",
        )
        np.testing.assert_array_equal(selected[:300], np.arange(300))
        np.testing.assert_array_equal(
            np.histogram(selected, bins=[0, 600, 840, 900])[0], [525, 60, 15]
        )
        self.assertTrue(np.all(np.diff(logits[selected, 0]) < 0))
        self.assertEqual(len(np.unique(selected)), 600)

    def test_balanced_pool_backfills_unavailable_level_quota(self):
        logits = np.arange(400, 0, -1, dtype=float)[:, None]
        valid = np.ones(400, dtype=bool)
        valid[350:] = False
        selected = self.geometry.select_pool(
            logits, valid, [[10, 35], [5, 8], [2, 5]], 340, policy="balanced"
        )
        np.testing.assert_array_equal(selected, np.arange(340))

    def test_pairwise_iou_handles_containment_degenerate_and_empty_boxes(self):
        boxes = np.array([[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.1, 0.1],
                          [0.5, 0.5, 0.0, 0.2]])
        gt = np.array([[0.5, 0.5, 0.2, 0.2]])
        np.testing.assert_allclose(self.geometry.pairwise_iou(boxes, gt)[:, 0], [1, .25, 0])
        self.assertEqual(self.geometry.pairwise_iou(boxes, np.empty((0, 4))).shape, (3, 0))

    def test_association_rules_distinguish_center_scale_and_iou(self):
        boxes = np.array([[.5, .5, .2, .2], [.649, .5, .2, .2],
                          [.59, .59, .1, .1], [.5, .5, .02, .02]])
        gt = np.array([[.5, .5, .2, .2]])
        expected = {"strict": [True, False, False, False],
                    "relaxed": [True, True, False, False],
                    "hybrid": [True, False, True, False]}
        for rule, eligible in expected.items():
            with self.subTest(rule=rule):
                actual = self.geometry.associate(boxes, gt, rule=rule)
                np.testing.assert_array_equal(actual["eligible"][:, 0], eligible)

    def test_ambiguous_candidate_keeps_existence_edges_but_has_no_owner(self):
        gt = np.array([[.5, .5, .2, .2], [.52, .5, .2, .2]])
        boxes = np.array([[.51, .5, .2, .2], [.5, .5, .2, .2], [.1, .1, .02, .02]])
        result = self.geometry.associate(boxes, gt)
        np.testing.assert_array_equal(result["owner"], [-2, 0, -1])
        np.testing.assert_array_equal(result["eligible"][0], [True, True])

    def test_representatives_use_unique_valid_edges_and_leave_uncovered_gt_unmatched(self):
        gt = np.array([[.3, .3, .1, .1], [.3, .3, .1, .1], [.9, .9, .1, .1]])
        boxes = np.array([[.3, .3, .1, .1], [.31, .3, .1, .1], [.6, .6, .1, .1]])
        association = self.geometry.associate(boxes, gt)
        for mode in ("geometry", "joint"):
            result = self.geometry.representatives(
                boxes, np.ones((3, 1)), gt, np.zeros(3, dtype=int), association, mode=mode
            )
            self.assertEqual(set(result["candidate_indices"]), {0, 1})
            self.assertEqual(set(result["gt_indices"]), {0, 1})
            self.assertTrue(association["eligible"][result["candidate_indices"], result["gt_indices"]].all())

    def test_joint_representative_can_trade_small_geometry_loss_for_class_score(self):
        boxes = np.array([[.5, .5, .2, .2], [.51, .5, .2, .2]])
        gt = boxes[:1]
        logits = np.array([[-8.0], [8.0]])
        association = self.geometry.associate(boxes, gt)
        geometry = self.geometry.representatives(boxes, logits, gt, [0], association)
        joint = self.geometry.representatives(boxes, logits, gt, [0], association, mode="joint")
        np.testing.assert_array_equal(geometry["candidate_indices"], [0])
        np.testing.assert_array_equal(joint["candidate_indices"], [1])

    def test_empty_gt_produces_background_and_no_representatives(self):
        boxes = np.array([[.5, .5, .2, .2]])
        gt = np.empty((0, 4))
        association = self.geometry.associate(boxes, gt)
        np.testing.assert_array_equal(association["owner"], [-1])
        result = self.geometry.representatives(boxes, np.zeros((1, 1)), gt, [], association)
        self.assertEqual(result["candidate_indices"].size, 0)
        self.assertEqual(result["gt_indices"].size, 0)

    def test_cache_report_distinguishes_coverage_capacity_and_new_coverage_retention(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cache = root / "cache"
            cache.mkdir()
            boxes = np.repeat([[.2, .2, .01, .01]], 302, axis=0)
            boxes[300] = [.8, .8, .01, .01]
            boxes[301] = [.5, .5, .01, .01]
            gt = boxes[[0, 300, 300]]
            np.savez(cache / "sample.npz", boxes=boxes, logits=np.arange(302, 0, -1)[:, None],
                     valid=np.ones(302, dtype=bool), spatial_shapes=[[10, 30], [1, 1], [1, 1]],
                     gt_boxes=gt, gt_labels=np.zeros(3, dtype=int), selected_indices=np.arange(300))
            outfile = root / "report.json"
            result = self.geometry.analyze_cache(cache, outfile)
            stored = json.loads(outfile.read_text())
            self.assertEqual(stored, result)
            rows = {(row["policy"], row["requested_m"], row["threshold"], row["group"]): row
                    for row in result["coverage"]}
            baseline = rows[("global", 300, .5, "all")]
            full = rows[("global", "full", .5, "all")]
            self.assertEqual(baseline["covered_gt"], 1)
            self.assertEqual(baseline["new_coverage_retention"], 0)
            self.assertEqual(full["covered_gt"], 3)
            self.assertEqual(full["maximum_matches"], 2)
            self.assertEqual(full["fixed_300_maximum_matches"], 2)
            self.assertAlmostEqual(full["fixed_300_match_capacity"], 2 / 3)
            self.assertEqual(full["new_coverage_retention"], 1)
            self.assertEqual(len(result["associations"]), 6)
            self.assertEqual(set(result["associations"][0]["representatives"]), {"geometry", "joint"})

    def test_fixed_300_capacity_is_capped_per_image_before_aggregation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cache = root / "cache"
            cache.mkdir()
            for image_index, gt_count in enumerate((301, 1)):
                positions = np.arange(301, dtype=float) / 301 + .001
                boxes = np.column_stack([positions, np.full(301, .5),
                                         np.full(301, .001), np.full(301, .001)])
                np.savez(cache / f"{image_index}.npz", boxes=boxes,
                         logits=np.arange(301, 0, -1)[:, None], valid=np.ones(301, dtype=bool),
                         spatial_shapes=[[1, 299], [1, 1], [1, 1]], gt_boxes=boxes[:gt_count],
                         gt_labels=np.zeros(gt_count, dtype=int), selected_indices=np.arange(300))
            result = self.geometry.analyze_cache(cache, root / "report.json")
            full = next(row for row in result["coverage"]
                        if row["policy"] == "global" and row["requested_m"] == "full"
                        and row["threshold"] == .5 and row["group"] == "all")
            self.assertEqual(full["maximum_matches"], 302)
            self.assertEqual(full["fixed_300_maximum_matches"], 301)
            self.assertAlmostEqual(full["fixed_300_match_capacity"], 301 / 302)

    def test_original_selection_reports_invalid_and_set_mismatch_separately(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cache = root / "cache"
            cache.mkdir()
            common = dict(boxes=np.repeat([[.5, .5, .1, .1]], 4, axis=0),
                          logits=np.array([[4.], [3.], [2.], [1.]]),
                          spatial_shapes=[[1, 2], [1, 1], [1, 1]],
                          gt_boxes=np.empty((0, 4)), gt_labels=np.empty(0, dtype=int))
            np.savez(cache / "order_only.npz", **common, valid=[True, True, True, True],
                     selected_indices=[1, 0])
            np.savez(cache / "invalid.npz", **common, valid=[True, False, True, True],
                     selected_indices=[0, 1])
            result = self.geometry.analyze_cache(cache, root / "report.json")
            self.assertEqual(result["original_selection_mismatch_images"], 2)
            self.assertEqual(result["original_selection_set_mismatch_images"], 1)
            self.assertEqual(result["original_selection_set_difference_count"], 2)
            self.assertEqual(result["original_selected_invalid_count"], 1)
            self.assertEqual(result["original_selection_order_only_mismatch_images"], 1)


if __name__ == "__main__":
    unittest.main()
