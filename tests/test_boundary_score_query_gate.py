"""Candidate-conditioned boundary gating preserves identity and gradient boundaries."""

import unittest

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd, DFINEBoundaryScore
from tests.test_boundary_score_model import FeatureEncoder, tiny_decoder


class BoundaryScoreQueryGateTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.memory = torch.randn(1, 400, 8, requires_grad=True)
        self.feature = torch.randn(1, 8, 20, 20, requires_grad=True)
        self.logits = torch.randn(1, 400, 2, requires_grad=True)
        self.anchors = torch.randn(1, 400, 4)
        self.bbox_head, self.score_head = nn.Linear(8, 4), nn.Linear(8, 2)

    def frontend(self, conditioned=False):
        return BoundaryScoreFrontEnd(hidden_dim=8, num_classes=2, pool_size=320,
                                      evidence_dim=4, query_conditioned=conditioned)

    def run_frontend(self, frontend):
        return frontend(self.memory, self.logits, self.anchors, self.feature,
                        self.bbox_head, self.score_head, [[20, 20]])

    def test_gate_initialization_does_not_shift_existing_weight_random_stream(self):
        torch.manual_seed(7)
        original = self.frontend(False)
        torch.manual_seed(7)
        conditioned = self.frontend(True)
        for key, value in original.state_dict().items():
            torch.testing.assert_close(conditioned.state_dict()[key], value, rtol=0, atol=0)
        for value in conditioned.query_gate.parameters():
            self.assertEqual(int(value.count_nonzero()), 0)
        self.assertIsNone(original.query_gate)

    def test_gate_identity_preserves_zero_and_nonzero_boundary_residual_outputs(self):
        original, conditioned = self.frontend(False), self.frontend(True)
        for nonzero in (False, True):
            if nonzero:
                with torch.no_grad():
                    original.delta_projection.weight.normal_(std=.2)
                    original.delta_projection.bias.fill_(.1)
            missing, unexpected = conditioned.load_state_dict(original.state_dict(), strict=False)
            self.assertEqual(set(missing), {'query_gate.weight', 'query_gate.bias'})
            self.assertFalse(unexpected)
            reference, actual = self.run_frontend(original), self.run_frontend(conditioned)
            for key in ('content', 'boxes_unact', 'enc_logits', 'enc_boxes'):
                torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)
            torch.testing.assert_close(actual['pool']['selected_local'], reference['pool']['selected_local'])
            torch.testing.assert_close(actual['pool']['boundary_delta'], reference['pool']['boundary_delta'], rtol=0, atol=0)
            if not nonzero:
                torch.testing.assert_close(actual['pool']['selected_local'], torch.arange(300)[None])

    def test_different_candidate_memory_modulates_the_same_boundary_evidence(self):
        frontend = BoundaryScoreFrontEnd(hidden_dim=1, num_classes=1, evidence_dim=1,
                                         normal=1, query_conditioned=True)
        with torch.no_grad():
            frontend.projection.weight.fill_(1.)
            frontend.projection.bias.zero_()
            frontend.boundary_encoder.weight.zero_()
            frontend.boundary_encoder.weight[0, 0] = 1.
            frontend.boundary_encoder.bias.zero_()
            frontend.query_gate.weight.fill_(1.)
        memory = torch.tensor([[[1.], [-1.]]], requires_grad=True)
        boxes = torch.tensor([[[.5, .5, .25, .25], [.5, .5, .25, .25]]])
        feature = torch.ones(1, 1, 8, 8, requires_grad=True)
        evidence = frontend._boundary_evidence(feature, boxes, (64, 64), pool_memory=memory)
        torch.testing.assert_close(evidence, 2 * memory.detach().sigmoid())
        self.assertGreater(float(evidence[0, 0, 0]), float(evidence[0, 1, 0]))
        evidence[0, 0, 0].backward()
        self.assertIsNone(memory.grad)
        self.assertGreater(float(frontend.query_gate.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(feature.grad.abs().sum()), 0.)

    def test_gate_adds_no_classification_gradient_to_candidate_memory_or_box_head(self):
        frontend = self.frontend(True)
        with torch.no_grad():
            frontend.delta_projection.weight.normal_(std=.2)
            frontend.query_gate.weight.normal_(std=.1)
        output = self.run_frontend(frontend)
        output['pool']['memory'].retain_grad()
        output['enc_logits'].square().mean().backward()
        self.assertIsNone(self.memory.grad)
        self.assertIsNone(output['pool']['memory'].grad)
        self.assertTrue(all(parameter.grad is None for parameter in self.bbox_head.parameters()))
        self.assertGreater(float(self.logits.grad.abs().sum()), 0.)
        self.assertGreater(float(frontend.query_gate.weight.grad.abs().sum()), 0.)

    def test_second_optimizer_step_reaches_gate_after_zero_residual_projection_opens(self):
        frontend = self.frontend(True)
        optimizer = torch.optim.SGD(frontend.parameters(), lr=.1)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            output = self.run_frontend(frontend)
            F.binary_cross_entropy_with_logits(output['enc_logits'], torch.zeros_like(output['enc_logits'])).backward()
            gradient = float(frontend.query_gate.weight.grad.abs().sum())
            if step:
                self.assertGreater(gradient, 0.)
            else:
                self.assertEqual(gradient, 0.)
            self.assertGreater(float(frontend.delta_projection.weight.grad.abs().sum()), 0.)
            optimizer.step()

    def test_only_gate_parameters_are_added_and_disabled_boundary_has_no_parameters(self):
        original = BoundaryScoreFrontEnd()
        conditioned = BoundaryScoreFrontEnd(query_conditioned=True)
        self.assertEqual(sum(p.numel() for p in conditioned.parameters())
                         - sum(p.numel() for p in original.parameters()), 8224)
        control = BoundaryScoreFrontEnd(use_boundary_score=False, query_conditioned=True)
        self.assertIsNone(control.query_gate)
        self.assertEqual(sum(p.numel() for p in control.parameters()), 0)
        base_model = DFINEBoundaryScore(nn.Identity(), FeatureEncoder(), tiny_decoder(), hidden_dim=8)
        model = DFINEBoundaryScore(nn.Identity(), FeatureEncoder(), tiny_decoder(), hidden_dim=8,
                                   query_conditioned=True)
        missing, unexpected = model.load_state_dict(base_model.state_dict(), strict=False)
        self.assertEqual(set(missing), {'frontend.query_gate.weight', 'frontend.query_gate.bias'})
        self.assertFalse(unexpected)
        self.assertTrue(model.frontend.query_conditioned)
        self.assertFalse(base_model.frontend.query_conditioned)
        self.assertEqual(model.frontend.selection_penalty, 0.)


if __name__ == '__main__':
    unittest.main()
