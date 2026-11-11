"""Small CPU examples fixing candidate-swap metric semantics."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


class CandidateSwapDiagnosticsTest(unittest.TestCase):
    def analyze(self, boxes, classes, gt_boxes, gt_labels, original, reranked,
                areas=None, targets=None):
        from tools.analysis.g5_candidate_swap_diagnostics import analyze_cache

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        cache = root / "cache"
        cache.mkdir()
        logits = np.full((len(boxes), 10), -2.0)
        logits[np.arange(len(boxes)), classes] = np.arange(len(boxes)) + 1.0
        rep = np.arange(len(boxes), dtype=float) * 2
        np.savez(cache / "1.npz", image_id=1, pool_ids=np.arange(len(boxes)) + 20,
                 boxes=np.asarray(boxes).reshape(-1, 4), logits=logits,
                 representative_logits=rep, score=logits.max(1) + 0.5 * rep,
                 original_indices=original, reranked_indices=reranked,
                 gt_boxes=np.asarray(gt_boxes).reshape(-1, 4), gt_labels=gt_labels,
                 gt_area=areas if areas is not None else np.full(len(gt_boxes), 100),
                 representative_targets=targets if targets is not None else
                 np.zeros(len(boxes), dtype=bool))
        report = analyze_cache(cache, root / "report")
        self.assertEqual(report, json.loads((root / "report/summary.json").read_text()))
        rows = [json.loads(row) for row in (root / "report/per_image.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["image_id"], 1)
        return report

    def test_duplicate_slots_use_one_owner_instead_of_union_coverage(self):
        a, miss = [0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]
        report = self.analyze([a, a, miss], [0, 0, 0], [a, a], [0, 0],
                              [0, 1], [0, 2], targets=[True, False, False])
        metric = report["groups"]["original"]["thresholds"]["0.5"]["geometry"]
        self.assertEqual(metric["hit_count"], 2)
        self.assertEqual(metric["matched_candidate_count"], 2)
        self.assertEqual(metric["unmatched_candidate_count"], 0)
        self.assertEqual(metric["coverage"]["all"]["covered_gt_count"], 2)
        self.assertEqual(metric["assigned_gt_count"], 1)
        self.assertEqual(metric["duplicate_slot_count"], 1)
        swap = report["swaps"]["0.5"]["geometry"]
        self.assertEqual(swap["outgoing"]["shared_covered_count"], 1)
        self.assertEqual(swap["incoming"]["no_hit_count"], 1)
        self.assertEqual(report["groups"]["kept"]["representative_target_count"], 1)
        self.assertAlmostEqual(report["score_scale"]["per_image_ratio_mean"], 1.0)

    def test_class_errors_and_gained_lost_coverage_by_original_area(self):
        a, b, c = [[v, v, 0.1, 0.1] for v in (0.2, 0.5, 0.8)]
        report = self.analyze([a, b, c], [0, 0, 2], [a, b, c], [0, 1, 2],
                              [0, 1], [0, 2], areas=[100, 32**2, 96**2],
                              targets=[False, True, True])
        outgoing = report["groups"]["outgoing"]["thresholds"]["0.5"]
        self.assertEqual(outgoing["geometry"]["hit_count"], 1)
        self.assertEqual(outgoing["class_aware"]["hit_count"], 0)
        self.assertEqual(outgoing["nearest_gt_class_accuracy"], 0.0)
        self.assertEqual(outgoing["representative_targets"]["geometry_hit_count"], 1)
        swap = report["swaps"]["0.5"]
        self.assertEqual(swap["geometry"]["coverage_change"]["all"]["gained_gt_count"], 1)
        self.assertEqual(swap["geometry"]["coverage_change"]["medium"]["lost_gt_count"], 1)
        self.assertEqual(swap["geometry"]["coverage_change"]["large"]["gained_gt_count"], 1)
        self.assertEqual(swap["class_aware"]["coverage_change"]["all"]["lost_gt_count"], 0)
        self.assertEqual(swap["geometry"]["incoming"]["exclusive_target_count"], 1)
        # A candidate can hit a same-class GT even when its nearest GT has another class.
        overlap = [0.23, 0.2, 0.1, 0.1]
        report = self.analyze([a], [1], [a, overlap], [0, 1], [0], [0])
        metric = report["groups"]["original"]["thresholds"]["0.5"]
        self.assertEqual(metric["class_aware"]["hit_count"], 1)
        self.assertEqual(metric["class_aware"]["assigned_gt_count"], 1)
        self.assertEqual(metric["class_aware"]["coverage"]["all"]["covered_gt_count"], 1)
        self.assertEqual(metric["nearest_gt_class_accuracy"], 0.0)

    def test_empty_gt_and_empty_swap_have_finite_counts_and_null_rates(self):
        report = self.analyze([[0.2, 0.2, 0.1, 0.1]], [0], [], [], [0], [0])
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["gt_count"], 0)
        self.assertEqual(report["groups"]["pool"]["best_iou_mean"], 0)
        incoming = report["groups"]["incoming"]
        self.assertEqual(incoming["candidate_count"], 0)
        self.assertIsNone(incoming["best_iou_mean"])
        self.assertIsNone(incoming["scores"]["max_class_logit"]["mean"])
        metric = report["groups"]["original"]["thresholds"]["0.5"]
        self.assertEqual(metric["geometry"]["hit_count"], 0)
        self.assertEqual(metric["geometry"]["unmatched_candidate_count"], 1)
        self.assertIsNone(metric["geometry"]["coverage"]["all"]["coverage_rate"])
        self.assertIsNone(metric["nearest_gt_class_accuracy"])
        self.assertIsNone(report["score_scale"]["per_image_ratio_mean"])


if __name__ == "__main__":
    unittest.main()
