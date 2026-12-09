"""Behavioral checks for fixed-pair, image-cluster intervention analysis."""

import copy
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch


MODULE_PATH = Path(__file__).resolve().parents[1] / "tools/analyze_query_neighbor_intervention.py"
SPEC = importlib.util.spec_from_file_location("query_neighbor_analysis", MODULE_PATH)
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)


def make_record():
    gt_boxes = torch.tensor([[0.0, 0.0, 0.1, 0.1]] * 7, dtype=torch.float64)
    coarse = torch.tensor([0.4, 0.6, 0.8, 0.4, 0.2, 0.0, 0.6])
    query_coarse = coarse[[0, 1, 2, 3, 4, 6]]
    states = {}
    finals = {
        "baseline": [0.4, 0.8, 0.9, 0.5, 0.3, 0.7],
        "neighbor": [0.8, 0.7, 0.9, 0.6, 0.4, 0.7],
        "background": [0.2, 0.8, 0.9, 0.55, 0.35, 0.7],
    }
    for arm, values in finals.items():
        final = gt_boxes[:6].clone()
        final[:, 2] *= torch.tensor(values, dtype=torch.float64)
        pre = gt_boxes[:6].clone()
        pre[:, 2] *= query_coarse
        logits = torch.zeros(6, 10, dtype=torch.float64)
        logits[torch.arange(6), torch.arange(6)] = 2.0
        logits[0, 0] = 2.0 if arm == "neighbor" else 0.0
        logits[0, 1] = 1.0
        states[arm] = {
            "boxes": {"pre": pre, "first_g5": (pre + final) / 2, "final": final},
            "logits": {"pre": logits - 0.5, "final": logits},
            "post_query_ids": torch.arange(6),
            "post_scores": logits.sigmoid().amax(-1),
            "post_labels": logits.argmax(-1),
            "first_query_relative_l2": torch.zeros(6),
        }
    removed_mass = torch.zeros(6, 8, 3, dtype=torch.float64)
    removed_mass[:3] = 0.01
    return {
        "image_id": 17,
        "orig_size": torch.tensor([100, 100]),
        "gt_boxes": gt_boxes,
        "gt_labels": torch.tensor([0, 1, 2, 3, 4, 0, 5]),
        "gt_area": torch.tensor([100] * 6 + [2048]),
        "gt_ids": torch.arange(7),
        "fixed_query_ids": torch.tensor([0, 1, 2, 3, 4, -1, 5]),
        "fixed_coarse_iou": coarse,
        "eligible": torch.tensor([True, True, True, True, False, False]),
        "removed_mass": removed_mass,
        "states": states,
    }


class QueryNeighborAnalysisTest(unittest.TestCase):
    def test_effect_signs_good_query_protection_and_coverage(self):
        record = make_record()
        record["states"]["neighbor"]["first_query_relative_l2"][4] = 0.01
        duplicate = copy.deepcopy(record)
        duplicate["states"]["neighbor"]["boxes"]["final"][0, 2] = 0
        summary, pairs = ANALYSIS.analyze_records([record, duplicate])

        self.assertEqual(summary["coverage"]["n_images"], 1)
        self.assertEqual(summary["coverage"]["n_duplicate_images"], 1)
        self.assertEqual(summary["coverage"]["n_small_gt"], 6)
        self.assertEqual(summary["coverage"]["n_matched_small_gt"], 5)
        self.assertEqual(summary["coverage"]["n_eligible_queries"], 4)
        self.assertEqual(summary["coverage"]["n_exposed_queries"], 3)
        self.assertAlmostEqual(summary["coverage"]["exposed_fraction_of_eligible"], 0.75)
        self.assertAlmostEqual(summary["coverage"]["mean_removed_mass_exposed"], 0.03)
        query_changes = summary["first_query_change"]["neighbor"]["unexposed"]
        self.assertEqual(query_changes["n_queries"], 3)
        self.assertEqual(query_changes["n_nonzero"], 1)
        self.assertAlmostEqual(query_changes["max_relative_l2"], 0.01)
        groups = summary["groups"]
        self.assertEqual(groups["all_small"]["n_gt"], 6)
        self.assertEqual(groups["all_small"]["n_matched"], 5)
        self.assertEqual(groups["all_small"]["n_unmatched"], 1)
        self.assertEqual(groups["exposed"]["n_gt"] + groups["unexposed"]["n_gt"], 6)
        self.assertEqual(sum(groups[key]["n_gt"] for key in ("weak", "good", "very_good")), 3)
        self.assertEqual(groups["baseline_good"]["n_gt"], 2)
        primary = groups["weak"]["comparisons"]["neighbor_minus_background"]["final_iou"]
        self.assertAlmostEqual(primary["mean"], 0.6)
        self.assertEqual(primary["improved_fraction"], 1.0)
        protection = groups["baseline_good"]["comparisons"]["neighbor_minus_baseline"]["final_iou"]
        self.assertAlmostEqual(protection["mean"], -0.05)
        self.assertEqual(protection["worsened_fraction"], 0.5)
        self.assertAlmostEqual(pairs[0]["metrics"]["baseline"]["final_gt_score"], 0.5)
        self.assertAlmostEqual(pairs[0]["metrics"]["baseline"]["final_margin"], -1.0)
        self.assertEqual(pairs[0]["metrics"]["neighbor"]["final_top1_correct"], 1.0)
        self.assertIsNone(pairs[5]["metrics"])
        # The unexposed group retains indirect changes from downstream self-attention.
        unexposed = groups["unexposed"]["comparisons"]["neighbor_minus_background"]["final_iou"]
        self.assertAlmostEqual(unexposed["mean"], 0.05)

    def test_bootstrap_resamples_images_and_preserves_gt_weights(self):
        # Nine positive GTs share one image; one negative GT is in another image.
        # Equal image weighting would incorrectly report zero instead of 0.8.
        image_ids = [11] * 9 + [22]
        differences = [1.0] * 9 + [-1.0]
        result = ANALYSIS.image_cluster_bootstrap(image_ids, differences, repetitions=1000, seed=0)
        self.assertAlmostEqual(result["mean"], 0.8)
        self.assertEqual(result["n_images"], 2)
        self.assertEqual(result["n_pairs"], 10)
        self.assertEqual(result["ci95"], [-1.0, 1.0])
        # Each bootstrap replicate draws two whole images, preserving all nine GTs.
        draws = np.random.default_rng(0).integers(0, 2, size=(1000, 2))
        totals = np.asarray([9.0, -1.0])[draws].sum(axis=1)
        counts = np.asarray([9, 1])[draws].sum(axis=1)
        self.assertAlmostEqual(result["bootstrap_std"], float(np.std(totals / counts, ddof=1)))
        empty = ANALYSIS.image_cluster_bootstrap([], [], repetitions=1000, seed=0)
        self.assertIsNone(empty["mean"])
        self.assertIsNone(empty["ci95"])


if __name__ == "__main__":
    unittest.main()
