"""Final matching changes supervision pairs, not native losses or their denominator."""
import importlib
import importlib.util
import unittest

import torch
from torch import nn

from src.zoo.dfine.dfine_criterion import DFINECriterion


class ScriptedMatcher(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, outputs, targets):
        pairs = [([0, 1], [0, 1]), ([0, 2], [1, 0]),
                 ([0, 2], [1, 0]), ([2], [0])]
        source, target = pairs[self.calls % len(pairs)]
        self.calls += 1
        return {'indices': [(torch.tensor(source), torch.tensor(target))]}


def fixture():
    boxes = torch.tensor([[[.2, .2, .1, .1]] * 300], requires_grad=True)
    boxes.data[0, 1] = torch.tensor([.7, .7, .15, .15])
    boxes.data[0, 2] = torch.tensor([.25, .25, .12, .12])
    item = dict(pred_logits=torch.zeros(1, 300, 2), pred_boxes=boxes)
    outputs = dict(item, aux_outputs=[dict(item)], pre_outputs=dict(item),
                   enc_aux_outputs=[dict(item)], enc_meta={'class_agnostic': False},
                   up=torch.tensor(.5), reg_scale=torch.tensor(4.))
    targets = [dict(labels=torch.tensor([0, 1]),
                    boxes=torch.tensor([[.22, .22, .1, .1], [.72, .72, .15, .15]]))]
    criterion = DFINECriterion(ScriptedMatcher(), {'loss_bbox': 5., 'loss_giou': 2.},
                               ['boxes'], num_classes=2, boxes_weight_format='iou')
    return criterion, outputs, targets


class FinalMatchingTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.final_matching_supervision'),
                             'Final matching helper is not implemented')
        self.capture_type = importlib.import_module('tools.final_matching_supervision').FinalMatchingCapture

    def test_native_forward_unchanged_and_own_loss_uses_final_pairs_union_denominator(self):
        criterion, outputs, targets = fixture()
        baseline = criterion(outputs, targets)
        original_boxes = criterion.loss_boxes
        capture = self.capture_type(criterion)
        try:
            capture.begin()
            native = criterion(outputs, targets)
            self.assertEqual(criterion.matcher.calls, 8)
            for key in baseline:
                torch.testing.assert_close(native[key], baseline[key], rtol=0, atol=0)
            self.assertEqual(capture.union_normalizer, 3.)
            self.assertEqual(capture.final_indices[0][0].tolist(), [0, 1])
            self.assertEqual(dict(zip(*(v.tolist() for v in capture.union_indices[0]))),
                             {0: 1, 1: 1, 2: 0})
            own = capture.weighted_losses(outputs, targets)
            self.assertEqual(criterion.matcher.calls, 8, 'Reusing matching must not call matcher again')
            meta = criterion.get_loss_meta_info('boxes', outputs, targets, capture.final_indices)
            expected = original_boxes(outputs, targets, capture.final_indices, 3., **meta)
            for key in ('loss_bbox', 'loss_giou'):
                torch.testing.assert_close(own[key+'_final_match'], expected[key]*criterion.weight_dict[key])
            self.assertEqual(len(meta['boxes_weight']), 2)
            gradients = torch.autograd.grad(sum(own.values()), outputs['pred_boxes'])[0]
            self.assertTrue(gradients[0, :2].abs().sum() > 0)
            self.assertEqual(gradients[0, 2:].count_nonzero(), 0)
        finally:
            capture.close()
        self.assertEqual(criterion.loss_boxes, original_boxes)
        self.assertEqual(len(criterion.matcher._forward_hooks), 0)

    def test_assignment_statistics_distinguish_extra_queries_and_target_conflicts(self):
        criterion, outputs, targets = fixture()
        capture = self.capture_type(criterion)
        try:
            capture.begin(); criterion(outputs, targets)
            counts = capture.assignment_stats(targets)
            for key, value in dict(images=1, target_gt_count=2, final_pairs=2, union_pairs=3,
                                   union_extra_queries=1, shared_queries=2,
                                   shared_query_gt_conflicts=1, final_unique_gt=2,
                                   union_unique_gt=2, images_gt_over_query_capacity=0).items():
                self.assertEqual(counts[key], value)
            self.assertTrue(all(type(value) is int for value in counts.values()))
        finally:
            capture.close()

    def test_begin_discards_previous_batch_and_rejects_wrong_final_outputs(self):
        criterion, outputs, targets = fixture()
        capture = self.capture_type(criterion)
        try:
            capture.begin(); criterion(outputs, targets)
            capture.begin()
            self.assertIsNone(capture.final_indices)
            self.assertIsNone(capture.union_normalizer)
            with self.assertRaises(RuntimeError):
                capture.weighted_losses(outputs, targets)
            criterion(outputs, targets)
            wrong = dict(outputs, pred_boxes=outputs['pred_boxes'].detach().clone()+.01)
            with self.assertRaises(RuntimeError):
                capture.weighted_losses(wrong, targets)
        finally:
            capture.close(); capture.close()

    def test_direct_native_box_loss_is_checked_before_nan_sanitization(self):
        criterion, outputs, targets = fixture()
        criterion.loss_boxes = lambda *args, **kwargs: {
            'loss_bbox': torch.tensor(float('nan')), 'loss_giou': torch.tensor(0.)}
        capture = self.capture_type(criterion)
        try:
            capture.begin(); criterion(outputs, targets)
            with self.assertRaises(FloatingPointError):
                capture.weighted_losses(outputs, targets)
        finally:
            capture.close()


if __name__ == '__main__':
    unittest.main()
