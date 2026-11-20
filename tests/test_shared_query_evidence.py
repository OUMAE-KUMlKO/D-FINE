"""Optional shared evidence gradients preserve hard selection and frozen G5."""

import inspect
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd, DFINEBoundaryScore
from tests.test_boundary_score_model import FeatureEncoder, tiny_decoder
from tests.test_query_conditioned_content import conditioned_case


class SharedQueryEvidenceTests(unittest.TestCase):
    def _frontend_case(self, detach=None):
        original, content, run, inputs = conditioned_case()
        if detach is not None:
            self.assertIn('detach_content_evidence', inspect.signature(BoundaryScoreFrontEnd).parameters)
            shared = BoundaryScoreFrontEnd(
                hidden_dim=16, num_classes=4, pool_size=360, evidence_dim=8,
                query_conditioned=True, use_query_content=True,
                content_query_conditioned=True, detach_content_evidence=detach,
            )
            shared.load_state_dict(content.state_dict())
            content = shared
        return original, content, run, inputs

    def _assert_score_only_parameters_have_no_grad(self, frontend):
        for name in ('boundary_encoder', 'fusion', 'delta_projection'):
            for parameter in getattr(frontend, name).parameters():
                self.assertIsNone(parameter.grad, name)

    def test_public_flags_default_to_detached_and_store_booleans(self):
        for cls in (BoundaryScoreFrontEnd, DFINEBoundaryScore):
            signature = inspect.signature(cls)
            self.assertIn('detach_content_evidence', signature.parameters)
            self.assertIs(signature.parameters['detach_content_evidence'].default, True)
        self.assertIs(BoundaryScoreFrontEnd().detach_content_evidence, True)
        self.assertIs(BoundaryScoreFrontEnd(detach_content_evidence=0).detach_content_evidence, False)
        model = DFINEBoundaryScore(
            nn.Identity(), FeatureEncoder(), tiny_decoder(), hidden_dim=8,
            use_query_content=True, content_query_conditioned=True,
            detach_content_evidence=0,
        )
        self.assertIs(model.detach_content_evidence, False)
        self.assertIs(model.frontend.detach_content_evidence, False)

    def test_default_keeps_content_gradient_isolated_from_evidence(self):
        _, content, run, inputs = self._frontend_case()
        with torch.no_grad():
            content.content_head.output_projection.weight.normal_(std=.1)
        output = run(content)
        self.assertFalse(output['pool']['selected_evidence'].requires_grad)
        output['content'].square().mean().backward()
        self.assertGreater(content.content_head.output_projection.weight.grad.abs().sum(), 0)
        for name, parameter in content.named_parameters():
            if not name.startswith('content_head.'):
                self.assertIsNone(parameter.grad, name)
        for value in inputs[:4]:
            self.assertIsNone(value.grad)

    def test_shared_evidence_preserves_values_order_boxes_and_single_sampling(self):
        _, content, run, _ = self._frontend_case(False)
        for nonzero in (False, True):
            with self.subTest(nonzero_content=nonzero):
                if nonzero:
                    with torch.no_grad():
                        content.content_head.output_projection.weight.normal_(std=.1)
                content.detach_content_evidence = True
                reference = run(content)
                content.detach_content_evidence = False
                projections = []
                handle = content.projection.register_forward_hook(lambda *_: projections.append(True))
                try:
                    with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sample:
                        actual = run(content)
                finally:
                    handle.remove()
                self.assertEqual(len(projections), 1)
                self.assertEqual(sample.call_count, 1)
                for key in ('content', 'boxes_unact', 'enc_logits', 'enc_boxes'):
                    torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)
                for key, value in reference['pool'].items():
                    torch.testing.assert_close(actual['pool'][key], value, rtol=0, atol=0)
                self.assertTrue(actual['pool']['selected_evidence'].requires_grad)
                self.assertFalse(actual['boxes_unact'].requires_grad)

    def test_content_gradient_reaches_shared_projection_without_query_box_or_score_path(self):
        _, content, run, inputs = self._frontend_case(False)
        memory, feature, logits, anchors, bbox_head, score_head = inputs
        with torch.no_grad():
            content.content_head.output_projection.weight.normal_(std=.1)
            content.content_head.query_gate.weight.normal_(std=.1)
        output = run(content)
        for name in ('memory', 'coarse_unact', 'logits'):
            output['pool'][name].retain_grad()
        output['content'].square().mean().backward()
        for module in (content.projection, content.content_head.input_projection,
                       content.content_head.output_projection, content.content_head.query_gate):
            self.assertGreater(module.weight.grad.abs().sum(), 0)
        # An unfrozen input leaf may receive gradients through the shared evidence.
        self.assertGreater(feature.grad.abs().sum(), 0)
        for value in (memory, logits, anchors):
            self.assertIsNone(value.grad)
        for name in ('memory', 'coarse_unact', 'logits'):
            self.assertIsNone(output['pool'][name].grad, name)
        for module in (bbox_head, score_head):
            self.assertTrue(all(parameter.grad is None for parameter in module.parameters()))
        self._assert_score_only_parameters_have_no_grad(content)

    def test_zero_content_output_opens_shared_projection_after_first_update(self):
        _, content, run, _ = self._frontend_case(False)
        optimizer = torch.optim.SGD(content.parameters(), lr=.1)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            output = run(content)
            if step == 0:
                self.assertEqual(output['pool']['content_delta'].count_nonzero(), 0)
            output['content'].square().mean().backward()
            self.assertGreater(content.content_head.output_projection.weight.grad.abs().sum(), 0)
            gradient = content.projection.weight.grad.abs().sum()
            if step:
                self.assertGreater(gradient, 0)
            else:
                self.assertEqual(gradient, 0)
            self._assert_score_only_parameters_have_no_grad(content)
            optimizer.step()

    def _check_frozen_decoder_loss(self, kind):
        self.assertIn('detach_content_evidence', inspect.signature(DFINEBoundaryScore).parameters)
        torch.manual_seed(27)
        encoder = nn.Sequential(nn.Conv2d(16, 16, 1), FeatureEncoder())
        encoder.hidden_dim = 16
        model = DFINEBoundaryScore(
            nn.Conv2d(16, 16, 1), encoder, tiny_decoder(), hidden_dim=8,
            query_pool_size=360, query_evidence_dim=8,
            checkpoint_strips=False, use_query_content=True, content_query_conditioned=True,
            detach_content_evidence=False,
        ).train()
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith('frontend.'))
        for module in (model.backbone, model.encoder, model.decoder, model.refiner):
            self.assertTrue(list(module.parameters()))
            module.eval()
        with torch.no_grad():
            model.frontend.delta_projection.weight.normal_(std=.2)
            model.frontend.content_head.output_projection.weight.normal_(std=.1)
            model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in model.decoder.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
        image = torch.randn(1, 16, 20, 20, requires_grad=True)
        output = model(image)
        if kind == 'classification':
            loss = F.binary_cross_entropy_with_logits(
                output['pred_logits'], torch.zeros_like(output['pred_logits']))
        else:
            loss = F.l1_loss(output['pred_boxes'], torch.full_like(output['pred_boxes'], .3))
        loss.backward()
        for module in (model.frontend.projection, model.frontend.content_head.input_projection,
                       model.frontend.content_head.output_projection):
            self.assertGreater(module.weight.grad.abs().sum(), 0)
        self._assert_score_only_parameters_have_no_grad(model.frontend)
        for name, parameter in model.named_parameters():
            if not name.startswith('frontend.'):
                self.assertIsNone(parameter.grad, name)
        # Freezing parameters does not disable the derivative with respect to inputs.
        self.assertGreater(image.grad.abs().sum(), 0)

    def test_real_decoder_classification_reaches_projection_with_g5_frozen(self):
        self._check_frozen_decoder_loss('classification')

    def test_real_decoder_localization_reaches_projection_with_g5_frozen(self):
        self._check_frozen_decoder_loss('localization')


if __name__ == '__main__':
    unittest.main()
