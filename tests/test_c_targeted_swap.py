import unittest

import torch

from src.zoo.dfine.matcher import HungarianMatcher
from tools.c_targeted_swap import targeted_feedback


def matcher():
    return HungarianMatcher(dict(cost_class=2., cost_bbox=5., cost_giou=2.),
                            use_focal_loss=True, alpha=.25, gamma=2.)


def fixture():
    logits = torch.full((1, 300, 10), -8.)
    boxes = torch.tensor([.1, .1, .02, .02]).repeat(1, 300, 1)
    target = dict(boxes=torch.tensor([[.5, .5, .1, .1], [.8, .8, .1, .1]]),
                  labels=torch.tensor([0, 1]))
    boxes[0, 1] = target['boxes'][1]
    logits[0, 1, 1] = 4.
    return dict(pred_logits=logits, pred_boxes=boxes), target


class TargetedSwapTest(unittest.TestCase):
    def test_new_geometry_has_finite_target_cost_without_fabricated_old_margin(self):
        original, target = fixture()
        swapped = {key:value.clone() for key,value in original.items()}
        swapped['pred_boxes'][0, 0] = target['boxes'][0]
        swapped['pred_logits'][0, 0, 0] = 3.
        result = targeted_feedback(original, swapped, target, 0, matcher())
        self.assertFalse(result['original']['margin']['valid'])
        self.assertIsNone(result['original']['margin']['value'])
        self.assertIsNone(result['budget_margin_delta'])
        self.assertTrue(result['swap']['margin']['covered'])
        self.assertLess(result['target_cost_delta'], 0)
        self.assertEqual(result['label'], 1)
        self.assertEqual(result['coverage']['0.5']['gain'], 1)

    def test_other_gt_loss_vetoes_target_improvement(self):
        original, target = fixture()
        swapped = {key:value.clone() for key,value in original.items()}
        swapped['pred_boxes'][0, 1] = target['boxes'][0]
        swapped['pred_logits'][0, 1, 0] = 3.
        result = targeted_feedback(original, swapped, target, 0, matcher())
        self.assertLess(result['target_cost_delta'], 0)
        self.assertTrue(result['guard'])
        self.assertEqual(result['label'], -1)
        self.assertEqual(result['coverage']['0.5']['loss'], 1)

    def test_identical_forward_is_zero_feedback(self):
        original, target = fixture()
        result = targeted_feedback(original, original, target, 0, matcher())
        self.assertEqual(result['target_cost_delta'], 0)
        self.assertEqual(result['label'], 0)
        self.assertFalse(result['guard'])

    def test_budget_margin_is_comparable_only_with_geometry_at_both_ends(self):
        original, target = fixture()
        original['pred_boxes'][0, 0] = target['boxes'][0]
        original['pred_logits'][0, 0, 0] = -10.
        swapped = {key:value.clone() for key,value in original.items()}
        swapped['pred_logits'][0, 0, 0] = -9.
        result = targeted_feedback(original, swapped, target, 0, matcher())
        self.assertAlmostEqual(result['budget_margin_delta'], 1.)
        self.assertFalse(result['original']['margin']['covered'])
        self.assertFalse(result['swap']['margin']['covered'])
        self.assertEqual(result['label'], 1)


if __name__ == '__main__':
    unittest.main()
