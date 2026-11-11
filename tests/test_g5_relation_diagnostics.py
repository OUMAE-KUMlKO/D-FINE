"""Small directed-graph examples for frozen relation-head diagnostics."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


class RelationDiagnosticsTest(unittest.TestCase):
    def analyze(self, owner, neighbors, valid, probabilities, selected):
        from tools.analysis.g5_relation_diagnostics import analyze_relations

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        cache = root / "cache"
        cache.mkdir()
        probabilities = np.asarray(probabilities, dtype=float)
        np.savez(cache / "1.npz", image_id=1, owner=owner,
                 neighbor_indices=neighbors, neighbor_valid=valid,
                 relation_logits=np.log(probabilities / (1 - probabilities)),
                 reranked_indices=selected)
        result = analyze_relations(cache, root / "report")
        self.assertEqual(result, json.loads((root / "report/summary.json").read_text()))
        return result

    def test_valid_directed_edges_exclude_background_and_ambiguity(self):
        result = self.analyze(
            [0, 0, 1, -1, -2],
            [[1, 2], [0, 2], [0, 1], [0, 1], [0, 1]],
            [[True, True], [False, True], [True, True], [True, True], [True, True]],
            [[.95, .1], [.99, .2], [.6, .3], [.99, .99], [.99, .99]], [0, 2])
        self.assertEqual(result["edges"]["valid_neighbor_count"], 9)
        self.assertEqual(result["edges"]["eligible_count"], 5)
        self.assertEqual(result["edges"]["same_instance_count"], 1)
        self.assertEqual(result["edges"]["different_instance_count"], 4)
        metric = result["thresholds"]["0.5"]
        self.assertEqual(metric["true_positive_count"], 1)
        self.assertEqual(metric["false_positive_count"], 1)
        self.assertEqual(metric["precision"], .5)
        self.assertEqual(metric["recall"], 1)
        self.assertEqual(metric["false_positive_rate"], .25)
        self.assertEqual(result["roc_auc"], 1)

    def test_visibility_requires_actual_selected_same_owner_neighbor(self):
        result = self.analyze(
            [0, 0, 0, 1, 1, -1], [[1], [3], [3], [4], [3], [0]],
            np.ones((6, 1), dtype=bool), np.full((6, 1), .8), [0, 1, 3])
        unselected = result["visibility"]["unselected_with_selected_same_owner"]
        self.assertEqual(unselected["candidate_count"], 2)
        self.assertEqual(unselected["visible_count"], 1)
        self.assertEqual(unselected["visibility_rate"], .5)
        selected = result["visibility"]["selected_with_other_selected_same_owner"]
        self.assertEqual(selected["candidate_count"], 2)
        self.assertEqual(selected["visible_count"], 1)
        self.assertEqual(selected["visibility_rate"], .5)

    def test_empty_eligible_edges_have_null_rates_not_nan(self):
        result = self.analyze([-1, -2], [[1], [0]], [[True], [True]],
                              [[.9], [.9]], [0])
        self.assertEqual(result["edges"]["eligible_count"], 0)
        self.assertIsNone(result["roc_auc"])
        self.assertIsNone(result["probabilities"]["same_instance"]["mean"])
        self.assertIsNone(result["thresholds"]["0.5"]["precision"])
        self.assertIsNone(result["visibility"]["unselected_with_selected_same_owner"]["visibility_rate"])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
