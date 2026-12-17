import unittest

import torch
from torch.nn import functional as F


class PoolQualitySupervisionTest(unittest.TestCase):
    def test_full_pool_targets_ignore_class_and_include_unselected_matches(self):
        from tools.c_pool_quality_supervision import pool_quality_targets, pool_quality_vfl
        boxes = torch.tensor([.1, .1, .02, .02]).repeat(1, 1200, 1)
        boxes[0, 0] = torch.tensor([.5, .5, .2, .2])
        boxes[0, 1100] = torch.tensor([.75, .75, .05, .1])
        boxes.requires_grad_()
        target_boxes = torch.tensor([[.5, .5, .2, .2], [.75, .75, .1, .1],
                                     [.8, .8, .1, .1]], requires_grad=True)
        pool = dict(boxes=boxes, selected_local=torch.arange(300)[None])
        indices = [(torch.tensor([0, 1100, 1199]), torch.arange(3))]
        targets = [dict(boxes=target_boxes, labels=torch.tensor([0, 1, 2]))]
        quality, positive = pool_quality_targets(pool, targets, indices)
        relabeled = [dict(boxes=target_boxes, labels=torch.tensor([9, 8, 7]))]
        other_quality, other_positive = pool_quality_targets(pool, relabeled, indices)
        self.assertEqual(quality.shape, (1, 1200))
        self.assertTrue(torch.equal(quality, other_quality))
        self.assertTrue(torch.equal(positive, other_positive))
        self.assertEqual(int(positive.sum()), 3)
        torch.testing.assert_close(quality[0, [0, 1100, 1199]], torch.tensor([1., .5, 0.]))
        self.assertFalse(quality.requires_grad)
        self.assertFalse(positive.requires_grad)
        scores = torch.zeros(1, 1200, requires_grad=True)
        scores.data[0, 1100] = -1.
        pool_quality_vfl(scores, quality, positive, 3).backward()
        self.assertLess(float(scores.grad[0, 1100]), 0.)
        self.assertEqual(float(scores.grad[0, 1199]), 0.)
        self.assertGreater(float(scores.grad[0, 1000]), 0.)
        self.assertIsNone(boxes.grad)
        self.assertIsNone(target_boxes.grad)

    def test_zero_iou_matched_positive_is_not_a_background_negative(self):
        from tools.c_pool_quality_supervision import pool_quality_vfl
        scores = torch.tensor([[4., 4.]], requires_grad=True)
        quality = torch.zeros_like(scores)
        positive = torch.tensor([[True, False]])
        loss = pool_quality_vfl(scores, quality, positive, 1)
        p = scores.detach().sigmoid()
        expected = .75 * p[0, 1].square() * F.softplus(scores[0, 1])
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertEqual(float(scores.grad[0, 0]), 0.)
        self.assertGreater(float(scores.grad[0, 1]), 0.)

    def test_exact_vfl_formula_detaches_targets_focal_weight_and_normalizer(self):
        from tools.c_pool_quality_supervision import pool_quality_vfl
        scores = torch.tensor([[.2, -.7, 1.3]], requires_grad=True)
        quality = torch.tensor([[.8, 0., 0.]], requires_grad=True)
        positive = torch.tensor([[1., 0., 1.]], requires_grad=True)
        normalizer = torch.tensor(4., requires_grad=True)
        loss = pool_quality_vfl(scores, quality, positive, normalizer)
        p = scores.detach().sigmoid()
        weight = quality.detach() + .75*p.square()*(1-positive.detach())
        expected = (F.binary_cross_entropy_with_logits(scores, quality.detach(), reduction='none')*weight).sum()/4
        torch.testing.assert_close(loss, expected)
        loss.backward()
        torch.testing.assert_close(scores.grad, weight*(p-quality.detach())/4)
        self.assertIsNone(quality.grad)
        self.assertIsNone(positive.grad)
        self.assertIsNone(normalizer.grad)
        with self.assertRaises(ValueError):
            pool_quality_vfl(scores[:, :1], quality, positive, 4)

    def test_correct_class_can_be_pushed_down_by_proxy_but_up_by_quality(self):
        from tools.c_pool_quality_supervision import pool_quality_vfl
        original_logits = torch.logit(torch.tensor([[[.6, .59]]]))
        self.assertEqual(int(original_logits.argmax(-1)), 0)
        delta = torch.zeros(1, 1, requires_grad=True)
        proxy = original_logits + delta[..., None]
        class_target = torch.tensor([[[.65, 0.]]])
        class_positive = torch.tensor([[[True, False]]])
        proxy_weight = class_target + .75*proxy.detach().sigmoid().square()*(~class_positive)
        proxy_loss = F.binary_cross_entropy_with_logits(proxy, class_target, weight=proxy_weight, reduction='sum')
        proxy_gradient = torch.autograd.grad(proxy_loss, delta)[0]
        score_delta = torch.zeros(1, 1, requires_grad=True)
        quality_loss = pool_quality_vfl(original_logits.amax(-1)+score_delta,
            torch.tensor([[.65]]), torch.tensor([[True]]), 1)
        quality_gradient = torch.autograd.grad(quality_loss, score_delta)[0]
        self.assertGreater(float(proxy_gradient), 0.)
        self.assertLess(float(quality_gradient), 0.)
        torch.testing.assert_close(proxy_gradient, torch.tensor([[.65*(.6-.65)+.75*.59**3]]))
        torch.testing.assert_close(quality_gradient, torch.tensor([[.65*(.6-.65)]]))


if __name__ == '__main__':
    unittest.main()
