import unittest

import torch

from tools.c_broad_confirmed import build_broad_confirmed_pairs, confirmed_ranking_loss


def fixture():
    boxes = torch.tensor([.1, .1, .02, .02]).repeat(1, 300, 1)
    logits = torch.full((1, 300, 10), -8.)
    target = dict(boxes=torch.tensor([[.5, .5, .1, .1], [.8, .8, .1, .1]]), labels=torch.tensor([0, 1]))
    boxes[0, 1] = target['boxes'][1]
    logits[0, 1, 1] = 4.
    original = dict(pred_boxes=boxes, pred_logits=logits)
    probe = {key:value.clone() for key,value in original.items()}
    probe['pred_boxes'][0, 299] = target['boxes'][0]
    probe['pred_logits'][0, 299, 0] = 3.
    swaps = [dict(slots=torch.tensor([299]), positive_pool=torch.tensor([450]),
        negative_pool=torch.tensor([299]), gt_indices=torch.tensor([0]), qualified=torch.tensor([False]))]
    return original, probe, [target], swaps


class BroadConfirmedTest(unittest.TestCase):
    def test_extra_confirmed_without_initial_class_or_geometry_requirement(self):
        original, probe, targets, swaps = fixture()
        pairs, stats = build_broad_confirmed_pairs(original, probe, targets, swaps)
        self.assertEqual(pairs['pos_pool_indices'].tolist(), [450])
        self.assertEqual(pairs['qualified'].tolist(), [False])
        self.assertEqual(stats['confirmed_extra'], 1)
        self.assertEqual(stats['guard_rejected_pairs'], 0)

    def test_other_gt_coverage_loss_rejects_joint_image_confirmation(self):
        original, probe, targets, swaps = fixture()
        probe['pred_boxes'][0, 1] = torch.tensor([.1, .1, .02, .02])
        pairs, stats = build_broad_confirmed_pairs(original, probe, targets, swaps)
        self.assertEqual(stats['own_confirmed_extra'], 1)
        self.assertEqual(stats['guard_rejected_extra'], 1)
        self.assertEqual(pairs['batch_indices'].numel(), 0)

    def test_geometry_alone_cannot_confirm(self):
        original, probe, targets, swaps = fixture()
        probe['pred_logits'][0, 299, 0] = -20.
        pairs, stats = build_broad_confirmed_pairs(original, probe, targets, swaps)
        self.assertEqual(stats['own_geometry'], 1)
        self.assertEqual(stats['own_budget'], 0)
        self.assertEqual(pairs['batch_indices'].numel(), 0)

    def test_scalar_loss_direction_and_empty_graph(self):
        scores = torch.tensor([[.3, -.1]], requires_grad=True)
        pairs = dict(batch_indices=torch.tensor([0]), pos_pool_indices=torch.tensor([1]), neg_pool_indices=torch.tensor([0]))
        loss = confirmed_ranking_loss(scores, pairs, 1)
        loss.backward()
        self.assertGreater(float(scores.grad[0, 0]), 0)
        self.assertLess(float(scores.grad[0, 1]), 0)
        scores.grad = None
        confirmed_ranking_loss(scores, {key:value[:0] for key,value in pairs.items()}, 0).backward()
        self.assertTrue(torch.equal(scores.grad, torch.zeros_like(scores)))


if __name__ == '__main__':
    unittest.main()
