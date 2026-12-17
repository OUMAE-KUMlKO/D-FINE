import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector


def ranking_case():
    gt = torch.tensor([[.1 * (index + 1), .2, .06, .06] for index in range(6)])
    labels = torch.tensor([0, 0, 0, 0, 0, 1])
    boxes = torch.cat((gt, torch.tensor([[.95, .95, .02, .02]]).expand(4, -1))).unsqueeze(0)
    boxes[0, 3] = torch.tensor([.95, .95, .02, .02])
    logits = torch.tensor([[[-1., -2.], [-2., -1.1], [.05, -1.], [-1.2, -2.], [-.9, -2.],
                            [-2., -.5], [.1, 0.], [.3, 0.], [0., .2], [.4, 0.]]])
    selected = logits.amax(-1).argsort(descending=True, stable=True)[:, :5]
    final_boxes = torch.tensor([.95, .95, .02, .02]).expand(1, 5, 4).clone()
    for position, pool_index in enumerate(selected[0]):
        if int(pool_index) == 2:
            final_boxes[0, position] = gt[2]
        if int(pool_index) == 6:
            final_boxes[0, position] = gt[4]
    pool = dict(logits=logits, boxes=boxes, selected_local=selected)
    outputs = dict(pred_logits=torch.zeros(1, 5, 2), pred_boxes=final_boxes)
    targets = [dict(boxes=gt, labels=labels)]
    return pool, outputs, targets, [(torch.arange(6), torch.arange(6))]


class QualifiedMissedRankingTest(unittest.TestCase):
    def test_qualified_positives_and_lowest_legal_negative_only(self):
        from tools.c_qualified_missed_ranking import build_qualified_missed_pairs
        pool, outputs, targets, indices = ranking_case()
        pool['logits'].requires_grad_()
        pool['boxes'].requires_grad_()
        pairs = build_qualified_missed_pairs(pool, outputs, targets, indices)
        self.assertEqual(pairs['batch_indices'].tolist(), [0, 0])
        self.assertEqual(pairs['pos_pool_indices'].tolist(), [0, 5])
        self.assertEqual(pairs['pos_labels'].tolist(), [0, 1])
        self.assertEqual(pairs['neg_pool_indices'].tolist(), [8, 8])
        self.assertFalse(any(value.requires_grad for value in pairs.values()))
        # Selected query6 is an unmatched candidate but represents GT4 at final.
        self.assertNotIn(6, pairs['neg_pool_indices'].tolist())

    def test_softplus_gradient_only_uses_positive_gt_and_negative_argmax_classes(self):
        from tools.c_qualified_missed_ranking import build_qualified_missed_pairs, qualified_missed_ranking_loss
        pool, outputs, targets, indices = ranking_case()
        pairs = build_qualified_missed_pairs(pool, outputs, targets, indices)
        logits = pool['logits'].clone().requires_grad_()
        normalizer = torch.tensor(2., requires_grad=True)
        loss = qualified_missed_ranking_loss(logits, pairs, normalizer)
        expected = (F.softplus(logits[0, 8, 1] - logits[0, 0, 0])
                    + F.softplus(logits[0, 8, 1] - logits[0, 5, 1])) / 2
        self.assertTrue(torch.equal(loss, expected))
        loss.backward()
        nonzero = torch.nonzero(logits.grad).tolist()
        self.assertEqual(nonzero, [[0, 0, 0], [0, 5, 1], [0, 8, 1]])
        self.assertLess(float(logits.grad[0, 0, 0]), 0)
        self.assertGreater(float(logits.grad[0, 8, 1]), 0)
        self.assertIsNone(normalizer.grad)

    def test_no_legal_negative_produces_differentiable_zero(self):
        from tools.c_qualified_missed_ranking import build_qualified_missed_pairs, qualified_missed_ranking_loss
        pool, outputs, targets, indices = ranking_case()
        outputs['pred_boxes'][:] = targets[0]['boxes'][0]
        pairs = build_qualified_missed_pairs(pool, outputs, targets, indices)
        self.assertEqual(len(pairs['batch_indices']), 0)
        logits = pool['logits'].clone().requires_grad_()
        loss = qualified_missed_ranking_loss(logits, pairs, 1.)
        self.assertEqual(float(loss), 0.)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))

    def test_final_coverage_enforces_global300_and_per_class100_budgets(self):
        from tools.c_qualified_missed_ranking import _final_coverage
        gt_boxes = torch.tensor([[.2, .2, .06, .06], [.5, .5, .06, .06], [.8, .8, .06, .06]])
        gt_labels = torch.tensor([0, 2, 1])
        boxes = torch.tensor([.05, .95, .02, .02]).expand(300, 4).clone()
        boxes[100], boxes[250], boxes[101] = gt_boxes[0], gt_boxes[1], gt_boxes[2]
        logits = torch.full((300, 10), -20.)
        logits[:101, 0] = torch.linspace(5., 4., 101)
        logits[101:, 1] = torch.linspace(3., 2., 199)
        logits[250, 2] = 1.
        top = logits.sigmoid().flatten().topk(300).indices
        self.assertIn(100 * 10, top.tolist())
        self.assertEqual(int(((top % 10) == 0).sum()), 101)
        self.assertNotIn(250 * 10 + 2, top.tolist())
        covered, contributed = _final_coverage(boxes, logits, gt_boxes, gt_labels)
        self.assertEqual(covered.tolist(), [False, False, True])
        self.assertEqual(torch.where(contributed)[0].tolist(), [101])

    def test_mlp_exact_recompute_preserves_pool_cache_sampling_and_model_state(self):
        from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd
        from tools.c_qualified_missed_ranking import CScoreMLP, CScoreCapture
        self.assertEqual(sum(parameter.numel() for parameter in CScoreMLP(BoundaryScoreFrontEnd()).parameters()), 20832)
        torch.manual_seed(3)
        model = TinyPoolDetector().requires_grad_(False)
        model.decoder = nn.Module()
        model.decoder.enc_score_head = model.score
        state_names = tuple(model.state_dict())
        scorer = CScoreMLP(model.frontend).requires_grad_(True)
        with CScoreCapture(model) as capture:
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                with torch.no_grad():
                    model()
                self.assertEqual(sampling.call_count, 1)
                actual_pool = capture.pool
                inputs = capture.inputs()
                shadow = scorer(*inputs)
                self.assertEqual(sampling.call_count, 1)
            self.assertIs(capture.pool, actual_pool)
            self.assertIs(capture.inputs()[0], inputs[0])
            self.assertFalse(any(value.requires_grad for value in inputs))
            self.assertTrue(torch.equal(shadow, actual_pool['logits']))
            shadow.sum().backward()
            scorer_ids = {id(parameter) for parameter in scorer.parameters()}
            self.assertTrue(any(parameter.grad is not None and bool(parameter.grad.abs().sum())
                                for parameter in scorer.parameters()))
            for parameter in model.parameters():
                if id(parameter) not in scorer_ids:
                    self.assertIsNone(parameter.grad)
        self.assertEqual(state_names, tuple(model.state_dict()))
        self.assertIsNone(capture.pool)


if __name__ == '__main__':
    unittest.main()
