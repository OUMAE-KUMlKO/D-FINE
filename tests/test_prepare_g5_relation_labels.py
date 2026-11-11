import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.prepare_g5_relation_labels import classify_relation_owner, read_ignore_boxes


class RelationLabelPreparationTest(unittest.TestCase):
    def test_near_gt_is_unknown_and_existing_assignments_are_preserved(self):
        boxes = np.array([[.2, .2, .1, .1], [.2, .2, .1, .1],
                          [.2, .2, .01, .01], [.32, .2, .1, .2],
                          [.8, .8, .1, .1]], dtype=np.float32)
        owner = np.array([3, -2, -1, -1, -1])
        original = owner.copy()
        result = classify_relation_owner(boxes, owner, np.array([[.2, .2, .2, .2]]),
                                         np.empty((0, 4)))
        np.testing.assert_array_equal(result["relation_owner"], [3, -2, -2, -2, -1])
        np.testing.assert_array_equal(result["clear_background"], [False, False, False, False, True])
        np.testing.assert_array_equal(owner, original)

    def test_positive_overlap_with_ignore_excludes_background(self):
        boxes = np.array([[.8, .8, .1, .1], [.5, .5, .1, .1]], dtype=np.float32)
        result = classify_relation_owner(boxes, np.array([-1, -1]), np.empty((0, 4)),
                                         np.array([[.83, .8, .1, .1]]))
        np.testing.assert_array_equal(result["relation_owner"], [-2, -1])
        np.testing.assert_array_equal(result["inside_or_overlapping_ignore"], [True, False])

    def test_empty_gt_and_raw_ignore_categories(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.txt"
            path.write_text("0,0,10,10,0,4,0,0\n20,0,10,10,1,0,0,0\n"
                            "40,0,10,10,1,11,0,0\n60,0,10,10,1,4,0,0\n")
            ignored = read_ignore_boxes(path, width=100, height=50)
        np.testing.assert_allclose(ignored, [[.05, .1, .1, .2], [.25, .1, .1, .2],
                                            [.45, .1, .1, .2]])
        result = classify_relation_owner(np.array([[.8, .8, .1, .1]]), np.array([-1]),
                                         np.empty((0, 4)), np.empty((0, 4)))
        np.testing.assert_array_equal(result["relation_owner"], [-1])


if __name__ == "__main__":
    unittest.main()
