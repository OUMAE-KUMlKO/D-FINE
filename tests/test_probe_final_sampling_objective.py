import unittest

import torch

from tools.probe_final_sampling_objective import fixed_pair_iou, iou_group_summary


class FinalSamplingProbeTests(unittest.TestCase):
    def test_iou_uses_explicit_query_gt_pairs_in_original_order(self):
        boxes = torch.tensor([[[.2, .2, .1, .1], [.7, .6, .2, .2]]])
        targets = [{'boxes': boxes[0, [1, 0]].clone()}]
        indices = [(torch.tensor([1, 0]), torch.tensor([0, 1]))]
        actual = fixed_pair_iou(boxes, targets, indices)
        torch.testing.assert_close(actual, torch.ones(2))
        wrong = fixed_pair_iou(boxes, targets, [(torch.tensor([0, 1]), torch.tensor([0, 1]))])
        torch.testing.assert_close(wrong, torch.zeros(2))

    def test_group_membership_is_fixed_by_source_final_iou_and_handles_empty_group(self):
        source = torch.tensor([.4, .5, .74, .75, .9])
        changed = torch.tensor([.6, .4, .8, .7, .9])
        groups = iou_group_summary(source, changed)
        self.assertEqual([groups[key]['matched_query_pairs'] for key in ('lt_0_5', '0_5_to_0_75', 'ge_0_75')], [1, 2, 2])
        self.assertEqual(groups['lt_0_5']['improved_fraction'], 1.)
        self.assertEqual(groups['ge_0_75']['improved_fraction'], 0.)
        self.assertAlmostEqual(groups['0_5_to_0_75']['delta_iou_mean'], -.02, places=6)
        empty = iou_group_summary(torch.tensor([.9]), torch.tensor([.95]))
        self.assertEqual(empty['lt_0_5']['matched_query_pairs'], 0)
        self.assertIsNone(empty['lt_0_5']['delta_iou_mean'])


if __name__ == '__main__':
    unittest.main()
