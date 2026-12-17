import unittest

import torch
from torch.nn import functional as F
from torchvision.ops import sigmoid_focal_loss

from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
from src.zoo.dfine.matcher import HungarianMatcher


def matcher():
    return HungarianMatcher(dict(cost_class=2., cost_bbox=5., cost_giou=2.),
                            use_focal_loss=True, alpha=.25, gamma=2.)


def pair_indices(batch_indices):
    batch = torch.tensor(batch_indices, dtype=torch.long)
    return dict(batch_indices=batch, probe_slots=torch.full_like(batch, 299),
                out_pool_indices=torch.zeros_like(batch), in_pool_indices=torch.ones_like(batch))


class ActualSwapFeedbackTest(unittest.TestCase):
    def test_actual_score_selector_remains_gt_free(self):
        from tools.c_actual_swap_feedback import plan_independent_local_probe
        pool = dict(logits=torch.tensor([[[1., -2.], [.9, -2.], [.8, -2.], [.7, -2.]]]),
            selection_scores=torch.tensor([[.9, .8, .7, 1.]]), selected_local=torch.tensor([[3, 0, 1]]),
            boxes=torch.tensor([[[.1, .1, .1, .1], [.6, .6, .2, .2],
                                 [.6, .6, .2, .2], [.2, .2, .1, .1]]]))
        override, pairs = plan_independent_local_probe(pool)
        self.assertEqual(override.tolist(), [[3, 0, 2]])
        self.assertEqual(pairs['out_pool_indices'].tolist(), [1])
        self.assertEqual(pairs['in_pool_indices'].tolist(), [2])
        self.assertGreater(float(pairs['pair_iou'][0]), 0.)

    def test_coverage_guard_overrules_improving_cost_and_no_new_gt_is_required(self):
        from tools.c_actual_swap_feedback import build_actual_swap_feedback
        logits = torch.full((3, 300, 10), -20.)
        logits[:, 0, 0] = torch.logit(torch.tensor(.01))
        boxes = torch.tensor([.1, .1, .02, .02]).repeat(3, 300, 1)
        boxes[:, 0] = torch.tensor([.5, .5, .2, .2])
        original = dict(pred_logits=logits.requires_grad_(), pred_boxes=boxes.requires_grad_())
        swapped = {key:value.detach().clone() for key,value in original.items()}
        swapped['pred_logits'][:2, 0, 0] = torch.logit(torch.tensor(.99))
        swapped['pred_boxes'][0, 0, 0] += .08
        targets = [dict(labels=torch.tensor([0]), boxes=torch.tensor([[.5, .5, .2, .2]])) for _ in range(3)]
        result = build_actual_swap_feedback(original, swapped, targets, pair_indices([0, 1, 2]), matcher())
        self.assertEqual(result['labels'].tolist(), [-1, 1, 0])
        self.assertLess(float(result['delta'][0]), -1e-6)
        self.assertLess(float(result['delta'][1]), -1e-6)
        self.assertEqual(float(result['delta'][2]), 0.)
        self.assertEqual(result['guard_override'].tolist(), [True, False, False])
        self.assertEqual(result['guard_rejected_cost_improvement'].tolist(), [True, False, False])
        self.assertEqual(result['coverage']['loss'][0].tolist(), [1, 1])
        self.assertEqual(result['coverage']['gain'][1].tolist(), [0, 0])
        self.assertEqual(result['coverage']['loss'][1].tolist(), [0, 0])
        self.assertTrue(torch.equal(result['top300_original'][0], logits[0].detach().sigmoid().flatten().topk(300).indices))
        self.assertFalse(result['delta'].requires_grad)
        self.assertFalse(result['labels'].requires_grad)
        empty = build_actual_swap_feedback(original, swapped, targets, pair_indices([]), matcher())
        self.assertEqual(empty['labels'].numel(), 0)
        self.assertEqual(empty['image_labels'].tolist(), [0, 0, 0])

    def test_pair_loss_direction_ties_and_empty_graph(self):
        from tools.c_actual_swap_feedback import actual_swap_ranking_loss
        scores = torch.tensor([[.2, -.1, .7, .8, 1.3, -.4]], requires_grad=True)
        pairs = dict(batch_indices=torch.tensor([0, 0, 0]),
                     out_pool_indices=torch.tensor([0, 2, 4]), in_pool_indices=torch.tensor([1, 3, 5]))
        labels = torch.tensor([1., -1., 0.], requires_grad=True)
        normalizer = torch.tensor(2., requires_grad=True)
        loss = actual_swap_ranking_loss(scores, pairs, labels, normalizer)
        expected = (F.softplus(-(scores[0, 1]-scores[0, 0]))
                    +F.softplus(scores[0, 3]-scores[0, 2]))/2
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertGreater(float(scores.grad[0, 0]), 0.)
        self.assertLess(float(scores.grad[0, 1]), 0.)
        self.assertLess(float(scores.grad[0, 2]), 0.)
        self.assertGreater(float(scores.grad[0, 3]), 0.)
        self.assertTrue(torch.equal(scores.grad[0, 4:], torch.zeros(2)))
        self.assertIsNone(labels.grad)
        self.assertIsNone(normalizer.grad)
        scores.grad = None
        actual_swap_ranking_loss(scores, pairs, torch.zeros(3), 0).backward()
        self.assertTrue(torch.equal(scores.grad, torch.zeros_like(scores)))
        scores.grad = None
        actual_swap_ranking_loss(scores, pair_indices([]), torch.empty(0), 0).backward()
        self.assertTrue(torch.equal(scores.grad, torch.zeros_like(scores)))

    def test_focal_set_objective_matches_complete_manual_cost(self):
        from tools.c_actual_swap_feedback import focal_set_objective
        logits = torch.tensor([[[2., -1.], [-2., 1.], [-3., -2.]]], requires_grad=True)
        boxes = torch.tensor([[[.5, .5, .2, .2], [.2, .2, .12, .1],
                               [.8, .8, .05, .05]]], requires_grad=True)
        targets = [dict(labels=torch.tensor([0, 1]),
                        boxes=torch.tensor([[.5, .5, .2, .2], [.2, .2, .1, .1]]))]
        native = matcher()
        output = dict(pred_logits=logits, pred_boxes=boxes)
        costs = focal_set_objective(output, targets, native)
        source, destination = native(output, targets)['indices'][0]
        target = torch.zeros_like(logits[0])
        target[source, targets[0]['labels'][destination]] = 1
        positive = sigmoid_focal_loss(logits[0], torch.ones_like(target), alpha=.25, gamma=2., reduction='none').double()
        negative = sigmoid_focal_loss(logits[0], torch.zeros_like(target), alpha=.25, gamma=2., reduction='none').double()
        full_class = sigmoid_focal_loss(logits[0], target, alpha=.25, gamma=2., reduction='none').double().sum()
        decomposed = negative.sum()+(positive-negative)[source, targets[0]['labels'][destination]].sum()
        torch.testing.assert_close(full_class, decomposed, rtol=0, atol=1e-12)
        distance = torch.cdist(boxes[0], targets[0]['boxes'], p=1).double()
        giou = generalized_box_iou(box_cxcywh_to_xyxy(boxes[0]),
                                   box_cxcywh_to_xyxy(targets[0]['boxes'])).double()
        expected = (2*full_class+5*distance[source, destination].sum()
                    +2*(1-giou[source, destination]).sum())/2
        torch.testing.assert_close(costs['total'][0], expected, rtol=0, atol=1e-12)
        torch.testing.assert_close(costs['total'], costs['class_focal']+costs['bbox']+costs['giou'])
        self.assertEqual(costs['matched_count'].tolist(), [2])
        self.assertTrue(all(not value.requires_grad for value in costs.values()))


if __name__ == '__main__':
    unittest.main()
