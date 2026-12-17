import unittest

import torch


class EncoderPoolCeilingTest(unittest.TestCase):
    def test_invalid_anchors_are_excluded_before_sigmoid_and_regression_is_checked(self):
        from tools.diagnose_c_encoder_pool_ceiling import decode_positions
        anchors = torch.zeros(1, 4, 4)
        anchors[:, 1] = torch.inf
        regression = torch.zeros(1, 4, 4)
        regression[:, 2, 0] = torch.nan
        regression[:, 3, 2] = torch.inf
        result = decode_positions(regression, anchors)
        self.assertTrue(torch.equal(result['anchor_valid'], torch.tensor([[True, False, True, True]])))
        self.assertTrue(torch.equal(result['regression_valid'], torch.tensor([[True, True, False, False]])))
        self.assertTrue(torch.equal(result['valid'], torch.tensor([[True, False, False, False]])))
        self.assertTrue(bool(torch.isfinite(result['boxes'][:, 1]).all()))

    def test_coverage_groups_and_highest_native_rank_eligible_candidate(self):
        from tools.diagnose_c_encoder_pool_ceiling import analyze_candidates, summarize_records
        gt = torch.tensor([[.1, .1, .1, .1], [.5, .5, .1, .1],
                           [.85, .85, .1, .1], [.5, .85, .1, .1]])
        boxes = torch.stack((gt[0], gt[1], gt[2].clone(), gt[2], gt[3]))
        boxes[2, 0] += .02  # Lower IoU than candidate3, but higher native score.
        logits = torch.tensor([[9., 0.], [8., 0.], [7., 0.], [0., 6.], [10., 0.]])
        record = analyze_candidates(boxes, torch.tensor([True, True, True, True, False]), logits,
            torch.tensor([0, 1]), torch.tensor([0]), gt, torch.tensor([0, 0, 1, 0]),
            torch.tensor([True, False, True, False]), torch.tensor([0, 0, 1, 1, 2]))
        for threshold in ('0.3', '0.5'):
            value = record['thresholds'][threshold]
            self.assertTrue(torch.equal(value['covered']['full'], torch.tensor([True, True, True, False])))
            self.assertTrue(torch.equal(value['covered']['pool'], torch.tensor([True, True, False, False])))
            self.assertTrue(torch.equal(value['covered']['selected'], torch.tensor([True, False, False, False])))
            self.assertTrue(torch.equal(value['full_without_pool'], torch.tensor([False, False, True, False])))
            self.assertTrue(torch.equal(value['pool_without_selected'], torch.tensor([False, True, False, False])))
            self.assertTrue(torch.equal(value['no_full'], torch.tensor([False, False, False, True])))
            missing = value['outside_candidate']
            self.assertEqual(missing['candidate_id'].tolist(), [2])
            self.assertEqual(missing['native_rank'].tolist(), [4])  # Invalid high-score candidate still occupies native rank1.
            self.assertEqual(missing['level'].tolist(), [1])
            self.assertEqual(missing['gt_class_probability'].tolist(), [.5])
            self.assertFalse(bool(missing['native_class_correct'][0]))
            self.assertTrue(bool(missing['any_eligible_native_class_correct'][0]))
        summary = summarize_records([record])
        self.assertEqual(summary['small']['at_iou']['0.5']['covered']['full'], 2)
        self.assertEqual(summary['other']['at_iou']['0.5']['no_full'], 1)

    def test_pool_scatter_uses_native_boxes_without_mutating_observed_full_boxes(self):
        from tools.diagnose_c_encoder_pool_ceiling import reconcile_pool_boxes
        full = torch.full((4, 4), .5)
        before = full.clone()
        ids = torch.tensor([2, 0])
        native = full[ids].clone()
        native[0, 0] += 1e-6
        corrected, error = reconcile_pool_boxes(full, ids, native)
        self.assertTrue(torch.equal(full, before))
        self.assertTrue(torch.equal(corrected[ids], native))
        self.assertGreater(error, 0.)
        self.assertLess(error, 1e-5)


if __name__ == '__main__':
    unittest.main()
