"""Cross-set representatives may suppress either native or incoming redundancy."""

import unittest

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import (
    BoundaryScoreFrontEnd, DFINEBoundaryScore, _representative_mask,
    representative_set_selection,
)
from tests.test_boundary_score_model import FeatureEncoder, tiny_decoder


def ranked(scores, count):
    return scores.argsort(dim=1, descending=True, stable=True)[:, :count]


class BoundaryScoreRepresentativeTest(unittest.TestCase):
    def test_stronger_incoming_can_replace_native_duplicate(self):
        scores = torch.tensor([[1.8, 1.5, 2., 1.4]], requires_grad=True)
        boxes = torch.tensor([[[.2, .2, .2, .2], [.8, .8, .1, .1],
                                [.2, .2, .2, .2], [.8, .2, .1, .1]]], requires_grad=True)
        selected, penalty = representative_set_selection(scores, boxes, ranked(scores, 2), num_queries=2)
        torch.testing.assert_close(selected, torch.tensor([[2, 1]]))
        torch.testing.assert_close(penalty, torch.tensor([[.5, 0., 0., 0.]]))
        self.assertFalse(penalty.requires_grad)

    def test_stronger_native_can_still_replace_incoming_duplicate(self):
        scores = torch.tensor([[2., 1.4, 1.7, 1.3]])
        boxes = torch.tensor([[[.2, .2, .2, .2], [.8, .8, .1, .1],
                                [.2, .2, .2, .2], [.8, .2, .1, .1]]])
        selected, penalty = representative_set_selection(scores, boxes, ranked(scores, 2), num_queries=2)
        torch.testing.assert_close(selected, torch.tensor([[0, 1]]))
        torch.testing.assert_close(penalty, torch.tensor([[0., 0., .5, 0.]]))

    def test_every_local_representative_is_unpenalized_and_retained(self):
        scores = torch.tensor([[3., 2.7, 1., 2.8, 2.6, .9]])
        boxes = torch.tensor([[[.2, .2, .1, .1], [.8, .8, .1, .1], [.5, .5, .1, .1],
                                [.8, .8, .1, .1], [.2, .2, .1, .1], [.5, .8, .1, .1]]])
        initial = ranked(scores, 3)
        mask = _representative_mask(scores, boxes, initial, num_queries=3)
        torch.testing.assert_close(mask, torch.tensor([[True, True, False]]))
        selected, penalty = representative_set_selection(scores, boxes, initial, num_queries=3)
        representatives = initial[mask]
        self.assertTrue(bool(torch.isin(representatives, selected[0]).all()))
        self.assertEqual(int(penalty[0, representatives].count_nonzero()), 0)
        self.assertEqual(len(selected[0].unique()), 3)

    def test_nonrepresentative_cannot_suppress_the_next_candidate_in_a_chain(self):
        scores = torch.tensor([[3., 2.4, .5, 2.5, 2.3, .1]])
        boxes = torch.tensor([[[.3, .5, .6, .6], [.4, .5, .6, .6], [.1, .9, .1, .1],
                                [.35, .5, .6, .6], [.4, .5, .6, .6], [.9, .9, .1, .1]]])
        initial = ranked(scores, 3)
        torch.testing.assert_close(initial, torch.tensor([[0, 3, 1]]))
        torch.testing.assert_close(_representative_mask(scores, boxes, initial, num_queries=3),
                                   torch.tensor([[True, False, False]]))
        _, penalty = representative_set_selection(scores, boxes, initial, num_queries=3)
        self.assertGreater(float(penalty[0, 3]), 0.)
        self.assertEqual(float(penalty[0, 1]), 0.)  # Incoming 3 is not an anchor.
        self.assertEqual(float(penalty[0, 4]), 0.)  # Native 1 is not an anchor either.

    def test_equal_scores_use_stable_pool_index_and_zero_strength_is_identity(self):
        scores = torch.tensor([[2., 1.8, 2., 1.7]], dtype=torch.float16)
        boxes = torch.tensor([[[.2, .2, .2, .2], [.8, .8, .1, .1],
                                [.2, .2, .2, .2], [.8, .2, .1, .1]]])
        initial = ranked(scores, 2)
        torch.testing.assert_close(initial, torch.tensor([[0, 2]]))
        mask = _representative_mask(scores, boxes, initial, num_queries=2)
        torch.testing.assert_close(mask, torch.tensor([[True, False]]))
        selected, penalty = representative_set_selection(scores, boxes, initial, num_queries=2)
        torch.testing.assert_close(selected, torch.tensor([[0, 1]]))
        self.assertEqual(penalty.dtype, torch.float32)
        selected, penalty = representative_set_selection(scores, boxes, initial, num_queries=2, strength=0)
        torch.testing.assert_close(selected, initial)
        self.assertEqual(int(penalty.count_nonzero()), 0)

    def test_frontend_zero_init_and_supervised_logits_keep_original_contract(self):
        torch.manual_seed(12)
        baseline = BoundaryScoreFrontEnd(hidden_dim=8, num_classes=2, pool_size=320, evidence_dim=4)
        guarded = BoundaryScoreFrontEnd(hidden_dim=8, num_classes=2, pool_size=320, evidence_dim=4,
                                        selection_penalty=.5, selection_mode='representative')
        guarded.load_state_dict(baseline.state_dict(), strict=True)
        self.assertEqual(set(baseline.state_dict()), set(guarded.state_dict()))
        self.assertEqual(sum(p.numel() for p in baseline.parameters()), sum(p.numel() for p in guarded.parameters()))
        memory = torch.randn(1, 400, 8, requires_grad=True)
        feature = torch.randn(1, 8, 20, 20)
        logits = torch.randn(1, 400, 2, requires_grad=True)
        score_head, bbox_head = nn.Linear(8, 2), nn.Linear(8, 4)
        nn.init.zeros_(bbox_head.weight)
        nn.init.zeros_(bbox_head.bias)
        anchors = torch.logit(torch.tensor([.5, .5, .4, .4]))[None, None].expand(1, 400, -1)
        args = (memory, logits, anchors, feature, bbox_head, score_head, [[20, 20]])
        initial = guarded(*args)
        torch.testing.assert_close(initial['pool']['selected_local'], torch.arange(300)[None])
        with torch.no_grad():
            baseline.delta_projection.bias[0] = 2.
            score_head.weight[:, 0] = torch.tensor([1., -1.])
        guarded.load_state_dict(baseline.state_dict(), strict=True)
        original, output = baseline(*args), guarded(*args)
        torch.testing.assert_close(output['enc_logits'], original['enc_logits'], rtol=0, atol=0)
        torch.testing.assert_close(output['enc_boxes'], original['enc_boxes'], rtol=0, atol=0)
        pool, selected = output['pool'], output['pool']['selected_local']
        self.assertGreater(float(pool['selection_penalty'].sum()), 0.)
        for key, source in (('content', 'memory'), ('boxes_unact', 'coarse_unact')):
            expected = pool[source].gather(1, selected[..., None].expand(-1, -1, pool[source].shape[-1]))
            torch.testing.assert_close(output[key], expected, rtol=0, atol=0)
            self.assertFalse(output[key].requires_grad)
        output['enc_logits'].retain_grad()
        F.binary_cross_entropy_with_logits(output['enc_logits'], torch.zeros_like(output['enc_logits'])).backward()
        self.assertTrue(bool((output['enc_logits'].grad.abs().sum(-1) > 0).all()))
        self.assertGreater(float(guarded.delta_projection.weight.grad.abs().sum()), 0.)
        self.assertIsNone(bbox_head.weight.grad)

    def test_wrapper_passes_mode_without_new_parameter_keys(self):
        model = DFINEBoundaryScore(nn.Identity(), FeatureEncoder(), tiny_decoder(), hidden_dim=8,
                                   selection_penalty=.5, selection_mode='representative')
        self.assertEqual(model.frontend.selection_mode, 'representative')
        self.assertEqual(BoundaryScoreFrontEnd(use_boundary_score=False).selection_mode, 'retained')
        with self.assertRaises(ValueError):
            BoundaryScoreFrontEnd(selection_mode='unknown')


if __name__ == '__main__':
    unittest.main()
