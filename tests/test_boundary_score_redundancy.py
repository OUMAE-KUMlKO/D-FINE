"""Retained native queries may softly lower redundant incoming candidates."""

import unittest

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import (
    BoundaryScoreFrontEnd, DFINEBoundaryScore, retained_set_selection,
)
from tests.test_boundary_score_model import FeatureEncoder, tiny_decoder


def ranked(scores, count):
    return scores.argsort(dim=1, descending=True, stable=True)[:, :count]


class BoundaryScoreRedundancyTest(unittest.TestCase):
    def test_duplicate_incoming_is_lowered_but_native_anchor_is_retained(self):
        scores = torch.tensor([[2., 1.4, 1.7, 1.3]], requires_grad=True)
        boxes = torch.tensor([[[.2, .2, .2, .2], [.8, .8, .1, .1],
                                [.2, .2, .2, .2], [.8, .2, .1, .1]]], requires_grad=True)
        result, penalty = retained_set_selection(scores, boxes, ranked(scores, 2), num_queries=2)
        torch.testing.assert_close(result, torch.tensor([[0, 1]]))
        torch.testing.assert_close(penalty, torch.tensor([[0., 0., .5, 0.]]))
        self.assertFalse(penalty.requires_grad)
        self.assertEqual(len(result[0].unique()), 2)

    def test_soft_penalty_follows_iou_ramp_and_disjoint_boxes_are_unchanged(self):
        scores = torch.tensor([[3., .1, 2.9, 2.8, 2.7]])
        boxes = torch.tensor([[[.5, .5, 1., 1.], [.9, .9, .1, .1],
                                [.5, .5, .9, 1.], [.5, .5, .8, 1.], [2., 2., .1, .1]]])
        result, penalty = retained_set_selection(scores, boxes, ranked(scores, 2), num_queries=2)
        torch.testing.assert_close(penalty, torch.tensor([[0., 0., .25, 0., 0.]]), atol=2e-7, rtol=1e-6)
        self.assertIn(0, result[0].tolist())
        disjoint = boxes.clone()
        disjoint[:, 2:, 0] += 3
        result, penalty = retained_set_selection(scores, disjoint, ranked(scores, 2), num_queries=2)
        torch.testing.assert_close(result, ranked(scores, 2))
        self.assertEqual(int(penalty.count_nonzero()), 0)

    def test_weaker_native_anchor_cannot_lower_a_stronger_incoming_candidate(self):
        scores = torch.tensor([[2., .1, 3., .2]])
        boxes = torch.ones(1, 4, 4) * .2
        result, penalty = retained_set_selection(scores, boxes, ranked(scores, 2), num_queries=2)
        torch.testing.assert_close(result, torch.tensor([[2, 0]]))
        self.assertEqual(float(penalty[0, 2]), 0.)
        torch.testing.assert_close(penalty[:, :2], torch.zeros(1, 2))

    def test_outside_candidates_and_unselected_native_candidates_cannot_act_as_anchors(self):
        scores = torch.tensor([[3., 1., .5, 2.5, 2.4, 2.3]])
        boxes = torch.tensor([[[.3, .5, .6, .6], [.9, .9, .1, .1], [.1, .9, .1, .1],
                                [.35, .5, .6, .6], [.4, .5, .6, .6], [.9, .9, .1, .1]]])
        selected = ranked(scores, 3)
        torch.testing.assert_close(selected, torch.tensor([[0, 3, 4]]))
        result, penalty = retained_set_selection(scores, boxes, selected, num_queries=3)
        self.assertGreater(float(penalty[0, 3]), 0.)
        self.assertEqual(float(penalty[0, 4]), 0.)  # Overlaps incoming 3, but not anchor 0 enough.
        self.assertEqual(float(penalty[0, 5]), 0.)  # Matches native 1, which was not retained.
        self.assertIn(0, result[0].tolist())

    def test_no_retained_anchors_and_zero_strength_are_safe_and_deterministic(self):
        scores = torch.tensor([[0., 0., 1., 1.]], dtype=torch.float16)
        boxes = torch.ones(1, 4, 4, dtype=torch.float16)
        selected = ranked(scores, 2)
        for strength in (0., .5):
            result, penalty = retained_set_selection(scores, boxes, selected, num_queries=2, strength=strength)
            torch.testing.assert_close(result, selected)
            self.assertEqual(penalty.dtype, torch.float32)
            self.assertEqual(int(penalty.count_nonzero()), 0)

    def test_frontend_preserves_native_zero_init_logits_and_full_pool_gradients(self):
        torch.manual_seed(11)
        baseline = BoundaryScoreFrontEnd(hidden_dim=8, num_classes=2, pool_size=320, evidence_dim=4)
        guarded = BoundaryScoreFrontEnd(hidden_dim=8, num_classes=2, pool_size=320, evidence_dim=4,
                                        selection_penalty=.5, selection_iou_threshold=.8)
        guarded.load_state_dict(baseline.state_dict(), strict=True)
        self.assertEqual(set(baseline.state_dict()), set(guarded.state_dict()))
        memory = torch.randn(1, 400, 8, requires_grad=True)
        feature = torch.randn(1, 8, 20, 20, requires_grad=True)
        score_head, bbox_head = nn.Linear(8, 2), nn.Linear(8, 4)
        nn.init.zeros_(bbox_head.weight)
        nn.init.zeros_(bbox_head.bias)
        anchors = torch.logit(torch.tensor([.5, .5, .4, .4]))[None, None].expand(1, 400, -1)
        logits = score_head(memory)
        args = (memory, logits, anchors, feature, bbox_head, score_head, [[20, 20]])
        original, output = baseline(*args), guarded(*args)
        for key in ('content', 'boxes_unact', 'enc_logits', 'enc_boxes'):
            torch.testing.assert_close(output[key], original[key], rtol=0, atol=0)
        pool = output['pool']
        torch.testing.assert_close(pool['selected_local'], torch.arange(300)[None])
        torch.testing.assert_close(original['pool']['selected_local'], ranked(original['pool']['logits'].amax(-1), 300))
        self.assertGreater(float(pool['selection_penalty'][:, 300:].sum()), 0.)
        torch.testing.assert_close(pool['selection_penalty'][:, :300], torch.zeros(1, 300))
        self.assertFalse(pool['selection_penalty'].requires_grad)
        self.assertFalse(output['content'].requires_grad)
        self.assertFalse(output['boxes_unact'].requires_grad)
        output['enc_logits'].retain_grad()
        F.binary_cross_entropy_with_logits(output['enc_logits'], torch.zeros_like(output['enc_logits'])).backward()
        self.assertTrue(bool((output['enc_logits'].grad[:, 300:].abs().sum(-1) > 0).all()))
        self.assertGreater(float(guarded.delta_projection.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(score_head.weight.grad.abs().sum()), 0.)

    def test_wrapper_passes_settings_and_pool_control_remains_unmodified(self):
        model = DFINEBoundaryScore(nn.Identity(), FeatureEncoder(), tiny_decoder(), hidden_dim=8,
                                   selection_penalty=.5, selection_iou_threshold=.85)
        self.assertEqual(model.frontend.selection_penalty, .5)
        self.assertEqual(model.frontend.selection_iou_threshold, .85)
        control = BoundaryScoreFrontEnd(hidden_dim=8, num_classes=2, pool_size=320,
                                        use_boundary_score=False, selection_penalty=.5)
        memory = torch.randn(1, 400, 8)
        logits = torch.randn(1, 400, 2, requires_grad=True)
        output = control(memory, logits, torch.zeros(1, 400, 4), torch.randn(1, 8, 20, 20),
                         nn.Linear(8, 4), nn.Linear(8, 2), [[20, 20]])
        torch.testing.assert_close(output['pool']['selected_local'], torch.arange(300)[None])
        self.assertEqual(int(output['pool']['selection_penalty'].count_nonzero()), 0)
        self.assertEqual(sum(parameter.numel() for parameter in control.parameters()), 0)


if __name__ == '__main__':
    unittest.main()
