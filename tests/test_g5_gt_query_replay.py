import unittest

import torch
from torchvision import tv_tensors

from tools.evaluate_boundary_query_selection import AuditedLoader, SelectionAudit


class GTReplayLoaderTest(unittest.TestCase):
    def test_current_batch_gt_is_normalized_and_cleared(self):
        samples = torch.zeros(1, 3, 100, 200)
        targets = [{"image_id": torch.tensor([7]),
                    "boxes": tv_tensors.BoundingBoxes([[20., 10., 60., 30.]],
                        format="XYXY", canvas_size=(100, 200)),
                    "labels": torch.tensor([3]), "area": torch.tensor([800.])}]
        audit = SelectionAudit("gt_geometry", capture_gt=True)
        iterator = iter(AuditedLoader([(samples, targets)], audit))
        actual_samples, actual_targets = next(iterator)
        self.assertIs(actual_samples, samples)
        self.assertIs(actual_targets, targets)
        self.assertEqual(audit.pending_ids, [7])
        torch.testing.assert_close(audit.pending_gt[0]["gt_boxes"],
                                   torch.tensor([[.2, .2, .2, .2]]))
        self.assertEqual(audit.pending_gt[0]["gt_labels"].tolist(), [3])
        self.assertEqual(audit.pending_gt[0]["gt_area"].tolist(), [800.])
        audit.batch_checked = True
        with self.assertRaises(StopIteration):
            next(iterator)
        self.assertIsNone(audit.pending_gt)
        self.assertIsNone(audit.pending_ids)

    def test_normal_replay_does_not_capture_gt(self):
        audit = SelectionAudit("original_top300")
        iterator = iter(AuditedLoader([(torch.zeros(1, 3, 2, 2),
                                      [{"image_id": torch.tensor(1)}])], audit))
        next(iterator)
        self.assertIsNone(audit.pending_gt)
        audit.batch_checked = True
        with self.assertRaises(StopIteration):
            next(iterator)


if __name__ == "__main__":
    unittest.main()
