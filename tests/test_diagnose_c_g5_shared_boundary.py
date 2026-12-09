from types import SimpleNamespace
import unittest

import torch

from tools.diagnose_c_g5_shared_boundary import (
    capture_geometry,
    selected_c_grid,
    timing_samples,
)


class Frontend(torch.nn.Module):
    def forward(self, pool):
        return {"pool": pool}


class PredictionHead:
    def _candidate_grid(self, positions, boxes, valid, image_size):
        return positions, valid, valid


class Event:
    def __init__(self, timestamp):
        self.timestamp = timestamp

    def elapsed_time(self, end):
        return end.timestamp - self.timestamp


class DiagnosticTests(unittest.TestCase):
    def test_c_grid_uses_selection_order_and_matches_g5_edge_order(self):
        pool = dict(boxes=torch.tensor([[[10., 0, 0, 0], [20., 0, 0, 0]]]),
                    selected_local=torch.tensor([[1, 0]]))

        def boundary_grid(boxes, image_size):
            self.assertEqual(image_size, (640, 640))
            edges = boxes[..., :1] + torch.arange(4)
            grid = edges[..., None, None, None].expand(1, 2, 4, 3, 3, 2)
            valid = (edges.remainder(4) == 1)[..., None, None].expand(1, 2, 4, 3, 3)
            return grid.reshape(1, 2, 36, 2), valid

        frontend = SimpleNamespace(_boundary_grid=boundary_grid)
        grid, valid = selected_c_grid(frontend, pool, (640, 640))
        self.assertEqual(grid[:, :, 0, 0, 0].tolist(), [[20, 22, 21, 23], [10, 12, 11, 13]])
        self.assertEqual(valid[0, :, 0, 0].tolist(), [False, False, True, False])

    def test_capture_ignores_other_heads_and_restores_hooks_after_exception(self):
        frontend, first, other = Frontend(), PredictionHead(), PredictionHead()
        model = SimpleNamespace(frontend=frontend, refiner=SimpleNamespace(heads=[first, other]))
        original = PredictionHead._candidate_grid
        grid, boxes, mask = torch.zeros(1), torch.ones(1), torch.ones(1, dtype=torch.bool)
        pool = dict(boxes=boxes, selected_local=torch.zeros(1, dtype=torch.long))
        with self.assertRaisesRegex(RuntimeError, "end of capture"):
            with capture_geometry(model, PredictionHead) as captured:
                self.assertIs(frontend(pool)["pool"], pool)
                other._candidate_grid(grid, boxes, mask, (640, 640))
                self.assertNotIn("g5", captured)
                self.assertIs(first._candidate_grid(grid, boxes, mask, (640, 640))[0], grid)
                self.assertIs(captured["g5"][0], grid)
                self.assertIs(captured["c_pool"]["boxes"], boxes)
                raise RuntimeError("end of capture")
        self.assertIs(PredictionHead._candidate_grid, original)
        self.assertFalse(frontend._forward_hooks)

    def test_timing_sums_chunks_inside_each_forward(self):
        rows = [dict(head=[(Event(1), Event(9))], sample=[(Event(2), Event(4)), (Event(6), Event(7))]),
                dict(head=[(Event(1), Event(12))], sample=[(Event(2), Event(5)), (Event(7), Event(9))])]
        self.assertEqual(timing_samples(rows, dict(head=1, sample=2)),
                         dict(head=[8, 11], sample=[3, 5]))
        with self.assertRaisesRegex(ValueError, "sample"):
            timing_samples(rows, dict(head=1, sample=1))
