import unittest

import torch


class FinalMatchingProbeTests(unittest.TestCase):
    def test_supervision_difference_ignores_order_and_detects_targets_or_extra_queries(self):
        from tools.probe_final_matching_sampling import supervision_sets_differ
        final = [(torch.tensor([0, 2]), torch.tensor([1, 0]))]
        reordered = [(torch.tensor([2, 0]), torch.tensor([0, 1]))]
        self.assertFalse(supervision_sets_differ(final, reordered))
        changed = [(torch.tensor([0, 2]), torch.tensor([0, 1]))]
        self.assertTrue(supervision_sets_differ(final, changed))
        extra = [(torch.tensor([0, 2, 3]), torch.tensor([1, 0, 1]))]
        self.assertTrue(supervision_sets_differ(final, extra))
        empty = [(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))]
        self.assertFalse(supervision_sets_differ(empty, empty))

    def test_fixed_box_replay_retains_indices_normalizer_meta_and_weights_once(self):
        from tools.probe_final_matching_sampling import fixed_weighted_box_loss
        from src.zoo.dfine.dfine_criterion import DFINECriterion
        criterion = DFINECriterion(matcher=torch.nn.Identity(),
            weight_dict={'loss_bbox': 5., 'loss_giou': 2.}, losses=['boxes'],
            boxes_weight_format='iou')
        outputs = {'pred_boxes': torch.tensor([[[.4, .4, .2, .2], [.7, .7, .2, .2]]])}
        targets = [{'boxes': torch.tensor([[.45, .4, .2, .2], [.7, .65, .2, .2]])}]
        indices = [(torch.tensor([1]), torch.tensor([0]))]
        normalizer = 3.
        metadata = {'boxes_weight': torch.tensor([.25])}
        raw = criterion.loss_boxes(outputs, targets, indices, normalizer, **metadata)
        value = fixed_weighted_box_loss(criterion.loss_boxes, criterion, outputs,
                                       targets, indices, normalizer, metadata)
        torch.testing.assert_close(value, 5*raw['loss_bbox']+2*raw['loss_giou'], rtol=0, atol=0)
        # The replay must use the captured source weights rather than recomputing them.
        fresh_meta = criterion.get_loss_meta_info('boxes', outputs, targets, indices)
        fresh = criterion.loss_boxes(outputs, targets, indices, normalizer, **fresh_meta)
        self.assertNotEqual(float(value), float(5*fresh['loss_bbox']+2*fresh['loss_giou']))

    def test_nonfinite_fixed_box_loss_is_rejected(self):
        from tools.probe_final_matching_sampling import fixed_weighted_box_loss
        from types import SimpleNamespace
        criterion = SimpleNamespace(weight_dict={'loss_bbox': 5., 'loss_giou': 2.})
        def broken(*args, **kwargs):
            return {'loss_bbox': torch.tensor(float('nan')), 'loss_giou': torch.tensor(0.)}
        with self.assertRaises(FloatingPointError):
            fixed_weighted_box_loss(broken, criterion, {}, [], [], 1., {})


if __name__ == '__main__':
    unittest.main()
