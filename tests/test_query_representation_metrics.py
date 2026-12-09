"""Synthetic checks for offline query diagnostics (no model or dataset needed)."""

import copy
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import query_representation_metrics as metrics


def record(image_id=1):
    boxes = torch.tensor([[0.1, 0.1, 0.5, 0.5]])
    return {
        "image_id": image_id,
        "orig_size": [100, 100],
        "gt_boxes": boxes.clone(),
        "gt_labels": torch.tensor([0]),
        "gt_area": torch.tensor([100.0]),
        "gt_ids": torch.tensor([11]),
        "boxes": {stage: boxes.clone() for stage in metrics.STAGES},
        "logits": {stage: torch.tensor([[1.0, 3.0]]) for stage in ("coarse", "pre", "final")},
        "locations": torch.full((1, 8, 12, 2), 0.25),
        "original_locations": torch.full((1, 8, 12, 2), 0.25),
        "attention_weights": torch.full((1, 8, 12), 1 / 12),
        "post_query_ids": torch.tensor([0]),
        "post_labels": torch.tensor([0]),
        "post_scores": torch.tensor([0.7]),
    }


def matches(detected=False):
    return {"1": {"0.5": [11] if detected else [], "0.75": [11] if detected else []}}


class CoverageTests(unittest.TestCase):
    def test_duplicate_queries_do_not_increase_gt_coverage(self):
        result = metrics.coverage_matching(np.array([[0.9, 0.0], [0.8, 0.0], [0.7, 0.0]]), 0.5)
        self.assertEqual(result["covered"].tolist(), [True, False])
        self.assertEqual(len(result["gt_ids"]), 1)

    def test_crowded_matching_prioritizes_cardinality_over_total_iou(self):
        # Two perfect edges have higher total IoU than the three valid edges.
        result = metrics.coverage_matching(np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.5], [0.5, 0.0, 0.0]]), 0.5)
        self.assertEqual(result["covered"].tolist(), [True, True, True])
        self.assertEqual(list(zip(result["query_ids"], result["gt_ids"])), [(0, 1), (1, 2), (2, 0)])

    def test_any_overlap_is_not_one_to_one_coverage(self):
        result = metrics.coverage_matching(np.array([[0.8, 0.7]]), 0.5)
        self.assertEqual(int(result["any_overlap"].sum()), 2)
        self.assertEqual(int(result["covered"].sum()), 1)

    def test_small_gt_competes_with_large_gt_in_same_assignment(self):
        item = record()
        item["gt_boxes"] = torch.tensor([[0.1, 0.1, 0.5, 0.5], [0.1, 0.1, 0.48, 0.48]])
        item["gt_labels"] = torch.tensor([0, 0])
        item["gt_area"] = torch.tensor([1600.0, 100.0])
        item["gt_ids"] = torch.tensor([11, 12])
        summary, rows = metrics.analyze_records([item], matches())
        result = summary["coverage"]["final"]["0.5"]
        self.assertEqual(result["all"]["one_to_one_covered"], 1)
        self.assertEqual(result["small"]["one_to_one_covered"], 0)
        self.assertEqual(result["small"]["any_query_overlap"], 1)
        self.assertIsNone(rows[1]["fixed_query_id"])


class FailureTests(unittest.TestCase):
    def test_wrong_argmax_can_still_be_a_real_coco_detection(self):
        summary, rows = metrics.analyze_records([record()], matches(True))
        self.assertEqual(rows[0]["diagnosis"]["0.5"], "detected")
        self.assertFalse(rows[0]["fixed_classification"]["final"]["top1_correct"])
        self.assertEqual(rows[0]["fixed_classification"]["final"]["gt_class_rank"], 2)
        self.assertEqual(summary["diagnostics"]["0.5"]["all"]["counts"]["detected"], 1)

    def test_true_class_post_entry_does_not_require_argmax(self):
        _, rows = metrics.analyze_records([record()], matches())
        self.assertEqual(rows[0]["diagnosis"]["0.5"], "matching_or_maxdet_competition")

    def test_true_class_missing_from_top300(self):
        item = record()
        item["post_labels"] = torch.tensor([1])
        _, rows = metrics.analyze_records([item], matches())
        self.assertEqual(rows[0]["diagnosis"]["0.5"], "true_class_not_in_top300")

    def test_no_geometric_candidate_takes_precedence_over_top300(self):
        item = record()
        item["boxes"]["final"] = torch.tensor([[0.7, 0.7, 0.9, 0.9]])
        _, rows = metrics.analyze_records([item], matches())
        self.assertEqual(rows[0]["diagnosis"]["0.5"], "no_geometric_candidate")


class SamplingTests(unittest.TestCase):
    def test_sampling_regions_are_disjoint_and_outside_is_explicit(self):
        points = np.array([[[0.35, 0.2], [0.5, 0.2], [0.8, 0.8], [1.2, 0.2]]])
        weights = np.array([[0.1, 0.2, 0.3, 0.4]])
        gt = np.array([[0.1, 0.1, 0.4, 0.4], [0.3, 0.1, 0.6, 0.4]])
        result = metrics.sampling_mass(points, weights, gt, 0)
        for name, expected in zip(("target", "other", "background", "outside"), (0.1, 0.2, 0.3, 0.4)):
            self.assertAlmostEqual(result["all"][name + "_mass"], expected)
        self.assertAlmostEqual(result["stride8"]["total_mass"], 0.6)
        self.assertAlmostEqual(result["stride8"]["target_conditional"], 1 / 6)
        self.assertAlmostEqual(result["stride8"]["outside_conditional"], 0.0)

    def test_sampling_uses_head_mean_and_keeps_original_geometry(self):
        item = record()
        item["locations"][:, :4] = 1.2
        summary, rows = metrics.analyze_records([item], matches())
        sample = rows[0]["sampling"]
        self.assertAlmostEqual(sample["actual"]["all"]["outside_mass"], 0.5)
        self.assertAlmostEqual(sample["original"]["all"]["target_mass"], 1.0)
        self.assertAlmostEqual(sample["delta_actual_minus_original"]["all"]["target_mass"], -0.5)
        self.assertEqual(summary["sampling"]["0.5"]["all"]["all"]["n_paired"], 1)


class InputOutputTests(unittest.TestCase):
    def test_rank_order_deduplicates_images_and_writes_json_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, later = record(), copy.deepcopy(record())
            later["gt_area"] = torch.tensor([1600.0])
            torch.save([later], root / "records_rank10.pt")
            torch.save([first], root / "records_rank2.pt")
            (root / "coco_matches.json").write_text(json.dumps(matches(True)))
            output = root / "report"
            metrics.main(["--input-dir", str(root), "--output", str(output)])
            summary = json.loads((output / "summary.json").read_text())
            with gzip.open(output / "gt_records.json.gz", "rt") as handle:
                rows = json.load(handle)
            self.assertEqual(summary["n_images"], 1)
            self.assertEqual(summary["n_duplicate_images_skipped"], 1)
            self.assertEqual(rows[0]["area"], 100.0)


if __name__ == "__main__":
    unittest.main()
