import json
import unittest

import torch

from tools.c_g5_boundary_geometry import GeometryAccumulator, analyze_geometry


class BoundaryGeometryTest(unittest.TestCase):
    image_size = (200, 100)

    def _inputs(self, queries=1):
        c_grid = torch.full((queries, 4, 3, 3, 2), 0.5)
        g5_grid = torch.full((queries, 4, 33, 5, 7, 2), 0.5)
        c_valid = torch.zeros(c_grid.shape[:-1], dtype=torch.bool)
        g5_valid = torch.zeros(g5_grid.shape[:-1], dtype=torch.bool)
        boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2]]).repeat(queries, 1)
        return c_grid, c_valid, g5_grid, g5_valid, boxes

    def _set_point(self, grid, valid, index, x, y):
        height, width = self.image_size
        grid[index] = torch.tensor([x / width, y / height])
        valid[index] = True

    def test_extent_coverage_uses_matching_edges_and_valid_points(self):
        inputs = self._inputs(2)
        c_grid, c_valid, g5_grid, g5_valid, boxes = inputs
        boxes[1, 2:] = 0.5
        self._set_point(c_grid, c_valid, (0, 0, 0, 0), 8, 20)
        self._set_point(c_grid, c_valid, (0, 0, 2, 2), 12, 24)
        self._set_point(c_grid, c_valid, (0, 1, 0, 0), 60, 150)
        for along, (x, y) in enumerate([(10, 22), (12, 24), (13, 22)]):
            self._set_point(g5_grid, g5_valid, (0, 0, 0, along, 3), x, y)
        self._set_point(g5_grid, g5_valid, (0, 1, 0, 0, 3), 60, 150)
        self._set_point(g5_grid, g5_valid, (0, 2, 0, 0, 3), 50, 100)

        result = analyze_geometry(*inputs, image_size=self.image_size)
        self.assertEqual(result["queries"], 2)
        self.assertEqual(result["image_size"], [200, 100])
        groups = result["groups"]
        self.assertEqual(groups["predicted_small"]["queries"], 1)
        self.assertEqual(groups["predicted_other"]["queries"], 1)
        self.assertAlmostEqual(groups["all"]["c_extent_coverage"]["mean"], 3 / 5)
        self.assertEqual(groups["all"]["c_extent_coverage"]["count"], 1)
        self.assertEqual(groups["all"]["g5_valid_points_per_query"]["mean"], 2.5)
        self.assertIsNone(groups["predicted_other"]["c_extent_coverage"]["median"])
        self.assertIsNone(groups["all"]["g5_edges"]["B"]["normal_span_px"]["p95"])
        self.assertEqual(groups["predicted_other"]["wide_band"]["1"]["points_per_query"]["mean"], 0)
        json.dumps(result, allow_nan=False)

    def test_candidate_intervals_and_compact_bands_use_input_pixels(self):
        inputs = self._inputs()
        _, _, g5_grid, g5_valid, _ = inputs
        self._set_point(g5_grid, g5_valid, (0, 0, 0, 0, 3), 2, 70)
        self._set_point(g5_grid, g5_valid, (0, 0, 0, 0, 0), 1, 70)
        self._set_point(g5_grid, g5_valid, (0, 0, 1, 4, 3), 8, 140)
        self._set_point(g5_grid, g5_valid, (0, 0, 2, 4, 0), 16, 140)
        self._set_point(g5_grid, g5_valid, (0, 1, 0, 0, 3), 70, 40)
        self._set_point(g5_grid, g5_valid, (0, 1, 1, 4, 3), 15, 50)
        self._set_point(g5_grid, g5_valid, (0, 2, 0, 0, 3), 70, 50)
        self._set_point(g5_grid, g5_valid, (0, 2, 1, 4, 3), 78, 52)
        self._set_point(g5_grid, g5_valid, (0, 3, 0, 0, 3), 70, 120)
        self._set_point(g5_grid, g5_valid, (0, 3, 1, 4, 3), 15, 124)

        group = analyze_geometry(*inputs, image_size=self.image_size)["groups"]["all"]
        for edge, span, spacing, overlap in (
            ("L", 15, 6, 26 / 16),
            ("T", 10, 10, 32 / 26),
            ("R", 8, 8, 32 / 24),
            ("B", 4, 4, 32 / 20),
        ):
            with self.subTest(edge=edge):
                metrics = group["g5_edges"][edge]
                self.assertAlmostEqual(metrics["normal_span_px"]["mean"], span, places=4)
                self.assertEqual(metrics["candidate_spacing_px"]["count"], 1)
                self.assertAlmostEqual(metrics["candidate_spacing_px"]["mean"], spacing, places=4)
                self.assertAlmostEqual(metrics["candidate_band_overlap_factor"]["mean"], overlap, places=5)
        for step, points in (("1", 205), ("2", 115), ("4", 70), ("8", 50)):
            band = group["wide_band"][step]
            self.assertEqual(band["points_per_query"]["median"], points)
            self.assertAlmostEqual(band["ratio_to_g5_valid_points"]["mean"], points / 10)

    def test_accumulator_merges_observations_before_summarizing(self):
        first = self._inputs()
        second = self._inputs(2)
        for i, point in enumerate((first, second, second)):
            c_grid, c_valid, g5_grid, g5_valid, _ = point
            query = max(0, i - 1)
            self._set_point(g5_grid, g5_valid, (query, 0, 0, 0, 3), 20, 40)
            if i == 2:
                self._set_point(c_grid, c_valid, (query, 0, 0, 0), 20, 40)

        accumulator = GeometryAccumulator(self.image_size)
        self.assertEqual(accumulator.update(*first)["queries"], 1)
        self.assertEqual(accumulator.update(*second)["queries"], 2)
        report = accumulator.summarize()
        self.assertEqual(report["queries"], 3)
        coverage = report["groups"]["all"]["c_extent_coverage"]
        self.assertAlmostEqual(coverage["mean"], 1 / 3)
        self.assertEqual(coverage["median"], 0)
        self.assertAlmostEqual(coverage["p90"], 0.8)
        self.assertAlmostEqual(coverage["p95"], 0.9)


if __name__ == "__main__":
    unittest.main()
