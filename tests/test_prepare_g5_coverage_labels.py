import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.prepare_g5_coverage_labels import coverage_validity, prepare_labels
from tools.prepare_g5_relation_labels import read_ignore_boxes


class CoverageLabelPreparationTest(unittest.TestCase):
    def test_real_ignore_regions_exclude_uncovered_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "image.txt"
            raw.write_text("0,0,8,8,0,4,0,0\n16,0,8,8,1,0,0,0\n"
                           "32,0,8,8,1,11,0,0\n48,0,8,8,1,4,0,0\n"
                           "48,0,0,8,0,0,0,0\n")
            ignored = read_ignore_boxes(raw, width=64, height=64)
        boxes = np.array([[x, .0625, .125, .125] for x in (.0625, .3125, .5625, .8125)])
        result = coverage_validity(boxes, np.empty((0, 4)), np.full(4, -1), ignored)
        np.testing.assert_array_equal(result["ignored_overlap"], [True, True, True, False])
        np.testing.assert_array_equal(result["new_valid"], [False, False, False, True])

    def test_edge_contact_is_not_positive_area_overlap(self):
        boxes = np.array([[.375, .125, .25, .25], [.375, .375, .25, .25]])
        result = coverage_validity(boxes, np.empty((0, 4)), np.full(2, -2),
                                   np.array([[.125, .125, .25, .25]]))
        np.testing.assert_array_equal(result["ignored_overlap"], [False, False])
        np.testing.assert_array_equal(result["new_valid"], [True, True])

    def test_half_iou_gt_ownership_overrides_ignore(self):
        boxes = np.array([[.5, .5, .5, .25]])
        result = coverage_validity(boxes, np.array([[.5, .5, .5, .5]]), np.array([-2]), boxes)
        np.testing.assert_array_equal(result["coverage_owner"], [0])
        np.testing.assert_array_equal(result["ignored_overlap"], [True])
        np.testing.assert_array_equal(result["old_valid"], [True])
        np.testing.assert_array_equal(result["new_valid"], [True])

    def test_relation_ambiguity_without_ignore_is_valid_zero_coverage(self):
        result = coverage_validity(np.array([[.75, .75, .125, .125]]),
                                   np.array([[.25, .25, .125, .125]]), np.array([-2]),
                                   np.empty((0, 4)))
        np.testing.assert_array_equal(result["coverage_owner"], [-1])
        np.testing.assert_array_equal(result["old_valid"], [False])
        np.testing.assert_array_equal(result["new_valid"], [True])

    def test_sidecars_and_manifest_keep_fit_and_calibration_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache_root, labels, raw_dir, output = [root / name for name in ("input", "old", "raw", "new")]
            for path in (cache_root / "cache", labels, raw_dir):
                path.mkdir(parents=True)
            annotation = root / "train.json"
            annotation.write_text(json.dumps({"images": [
                {"id": image_id, "file_name": f"{image_id}.jpg", "width": 64, "height": 64}
                for image_id in (1, 2)]}))
            (cache_root / "split.json").write_text(json.dumps({
                "fit_ids": [1], "calibration_ids": [2], "source_annotation": str(annotation)}))
            boxes = np.array([[.125, .125, .25, .25], [.75, .75, .125, .125]], dtype=np.float32)
            for image_id in (1, 2):
                np.savez_compressed(cache_root / "cache" / f"{image_id}.npz", image_id=image_id,
                                    boxes=boxes, gt_boxes=np.empty((0, 4), dtype=np.float32))
                np.savez_compressed(labels / f"{image_id}.npz", relation_owner=np.array([-1, -2]))
                (raw_dir / f"{image_id}.txt").write_text("0,0,16,16,0,0,0,0\n")
            report = prepare_labels(cache_root, labels, output, raw_dir)
            for split in ("fit", "calibration"):
                self.assertEqual(report["summary"][split]["image_count"], 1)
                self.assertEqual(report["summary"][split]["old_valid"], 1)
                self.assertEqual(report["summary"][split]["new_valid"], 1)
                self.assertEqual(report["summary"][split]["newly_valid"], 1)
                self.assertEqual(report["summary"][split]["newly_ignored"], 1)
            self.assertEqual(report["summary"]["total"]["candidate_count"], 4)
            self.assertEqual(json.loads((output / "manifest.json").read_text()), report)
            with np.load(output / "1.npz") as saved:
                self.assertEqual(set(saved.files), {"image_id", "ignored_overlap"})
                self.assertEqual(saved["ignored_overlap"].dtype, np.dtype(bool))
                np.testing.assert_array_equal(saved["ignored_overlap"], [True, False])
            with np.load(labels / "1.npz") as original:
                np.testing.assert_array_equal(original["relation_owner"], [-1, -2])


if __name__ == "__main__":
    unittest.main()
