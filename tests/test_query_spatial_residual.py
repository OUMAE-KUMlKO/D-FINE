"""Independent spatial content residual preserves the trained full head."""
import inspect
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import (
    BoundaryScoreFrontEnd, DFINEBoundaryScore, QueryConditionedContentHead,
)
from tests.test_boundary_score_model import FeatureEncoder, tiny_decoder
from tests.test_query_content_spatial import spatial_case


def residual_frontend(old, detach=False):
    model = BoundaryScoreFrontEnd(
        hidden_dim=16, num_classes=4, pool_size=360, evidence_dim=8,
        use_query_content=True, content_query_conditioned=True,
        detach_content_evidence=detach, content_spatial_mode='centered',
        content_spatial_residual=True,
    )
    loaded = model.load_state_dict(old.state_dict(), strict=False)
    assert loaded.missing_keys == ['content_head.spatial_residual_projection.weight']
    assert not loaded.unexpected_keys
    return model


def trained_head(residual=True):
    torch.manual_seed(82)
    head = QueryConditionedContentHead(4, 8, 6, spatial_residual=residual)
    with torch.no_grad():
        head.spatial_projection.weight.normal_(std=.3)
        head.output_projection.weight.normal_(std=.2)
        head.output_projection.bias.fill_(.7)
        head.query_gate.weight.normal_(std=.1)
        head.query_gate.bias.fill_(-5.)
    inputs = (torch.randn(2, 3, 4), torch.randn(2, 3, 8), torch.randn(2, 3, 6))
    return head, inputs


class SpatialResidualTests(unittest.TestCase):
    def test_defaults_preserve_state_and_add_only_zero_projection_when_enabled(self):
        for cls, key in ((BoundaryScoreFrontEnd, 'content_spatial_residual'),
                         (DFINEBoundaryScore, 'content_spatial_residual'),
                         (QueryConditionedContentHead, 'spatial_residual')):
            self.assertIn(key, inspect.signature(cls).parameters)
            self.assertIs(inspect.signature(cls).parameters[key].default, False)
        kwargs = dict(use_query_content=True, content_query_conditioned=True,
                      content_spatial_mode='centered')
        torch.manual_seed(7)
        old = BoundaryScoreFrontEnd(**kwargs)
        torch.manual_seed(7)
        model = BoundaryScoreFrontEnd(**kwargs, content_spatial_residual=True)
        self.assertIsNone(old.content_head.spatial_residual_projection)
        self.assertFalse(old.content_spatial_residual)
        self.assertTrue(model.content_spatial_residual)
        default = BoundaryScoreFrontEnd(**kwargs, content_spatial_residual=False)
        default.load_state_dict(old.state_dict(), strict=True)
        self.assertEqual(set(model.state_dict()) - set(old.state_dict()),
                         {'content_head.spatial_residual_projection.weight'})
        for key, value in old.state_dict().items():
            self.assertTrue(torch.equal(model.state_dict()[key], value), key)
        projection = model.content_head.spatial_residual_projection
        self.assertEqual(tuple(projection.weight.shape), (256, 32))
        self.assertIsNone(projection.bias)
        self.assertEqual(projection.weight.count_nonzero(), 0)
        self.assertEqual(sum(p.numel() for p in model.parameters())
                         - sum(p.numel() for p in old.parameters()), 8192)

    def test_default_forward_matches_original_full_head(self):
        head, inputs = trained_head(residual=False)
        base = head.input_projection(head.evidence_norm(inputs[0]))
        spatial = head.spatial_projection(F.layer_norm(inputs[2], (6,)))
        gate = 2 * head.query_gate(head.query_norm(inputs[1])).sigmoid()
        expected = head.output_projection(F.gelu(base + spatial) * gate)
        self.assertTrue(torch.equal(head(*inputs), expected))
        self.assertNotIn('spatial_residual_projection.weight', head.state_dict())

    def test_zero_residual_matches_trained_frontend_exactly_with_one_sample(self):
        old, run, _ = spatial_case('centered')
        with torch.no_grad():
            old.content_head.spatial_projection.weight.normal_(std=.2)
        model = residual_frontend(old)
        expected = run(old)
        with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sample:
            actual = run(model)
        self.assertEqual(sample.call_count, 1)
        self.assertGreater(old.content_head.spatial_projection.weight.abs().sum(), 0)
        for key in ('content', 'boxes_unact', 'enc_logits', 'enc_boxes'):
            self.assertTrue(torch.equal(actual[key], expected[key]), key)
        for key in expected['pool']:
            self.assertTrue(torch.equal(actual['pool'][key], expected['pool'][key]), key)
        self.assertFalse(actual['boxes_unact'].requires_grad)

    def test_residual_formula_is_independent_of_shared_gate_and_calls_activation_once(self):
        for approximate in ('none', 'tanh'):
            with self.subTest(approximate=approximate):
                head, inputs = trained_head()
                head.activation.approximate = approximate
                with torch.no_grad():
                    head.spatial_residual_projection.weight.normal_(std=.2)
                base = head.input_projection(head.evidence_norm(inputs[0]))
                spatial = head.spatial_projection(F.layer_norm(inputs[2], (6,)))
                active = F.gelu(base + spatial, approximate=approximate)
                delta = active - F.gelu(base, approximate=approximate)
                gate = 2 * head.query_gate(head.query_norm(inputs[1])).sigmoid()
                original = head.output_projection(active * gate)
                expected = original + head.spatial_residual_projection(delta)
                wrong = original + head.spatial_residual_projection(delta * gate)
                with patch.object(head.activation, 'forward', wraps=head.activation.forward) as activation:
                    actual = head(*inputs)
                self.assertEqual(activation.call_count, 1)
                self.assertTrue(torch.equal(actual, expected))
                self.assertFalse(torch.allclose(actual, wrong))

    def test_trained_residual_changes_only_content_with_one_sample(self):
        old, run, _ = spatial_case('centered')
        with torch.no_grad():
            old.content_head.spatial_projection.weight.normal_(std=.2)
        model = residual_frontend(old)
        with torch.no_grad():
            model.content_head.spatial_residual_projection.weight.normal_(std=.2)
        expected = run(old)
        with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sample:
            actual = run(model)
        self.assertEqual(sample.call_count, 1)
        self.assertFalse(torch.equal(actual['content'], expected['content']))
        for key in ('boxes_unact', 'enc_logits', 'enc_boxes'):
            self.assertTrue(torch.equal(actual[key], expected[key]), key)
        for key in expected['pool']:
            if key != 'content_delta':
                self.assertTrue(torch.equal(actual['pool'][key], expected['pool'][key]), key)

    def test_disabling_existing_spatial_projection_zeros_new_residual(self):
        head, inputs = trained_head()
        with torch.no_grad():
            head.spatial_residual_projection.weight.normal_(std=.2)
            head.spatial_projection.weight.zero_()
        captured = []
        hook = head.spatial_residual_projection.register_forward_hook(
            lambda _module, _inputs, output: captured.append(output))
        try:
            actual = head(*inputs)
        finally:
            hook.remove()
        base = head.input_projection(head.evidence_norm(inputs[0]))
        gate = 2 * head.query_gate(head.query_norm(inputs[1])).sigmoid()
        self.assertTrue(torch.equal(actual, head.output_projection(head.activation(base) * gate)))
        self.assertEqual(captured[0].count_nonzero(), 0)

    def test_residual_opens_gradients_after_update_and_preserves_detach_interfaces(self):
        for detach in (False, True):
            with self.subTest(detach=detach):
                old, run, inputs = spatial_case('centered', detach)
                with torch.no_grad():
                    old.content_head.spatial_projection.weight.normal_(std=.2)
                    # Isolate gradients from the new residual, preserving a nonzero Ws.
                    old.content_head.output_projection.weight.zero_()
                model = residual_frontend(old, detach)
                for step in range(2):
                    model.zero_grad(set_to_none=True)
                    for value in inputs[:4]:
                        value.grad = None
                    output = run(model)
                    spatial = output['pool']['content_spatial_evidence']
                    self.assertEqual(spatial.requires_grad, not detach)
                    self.assertEqual(output['pool']['selected_evidence'].requires_grad, not detach)
                    if not detach:
                        spatial.retain_grad()
                    output['content'].square().mean().backward()
                    gradient = model.content_head.spatial_residual_projection.weight.grad
                    self.assertTrue(torch.isfinite(gradient).all())
                    self.assertGreater(gradient.abs().sum(), 0)
                    ws_gradient = model.content_head.spatial_projection.weight.grad
                    self.assertEqual(bool(ws_gradient.count_nonzero()), step > 0)
                    if not detach:
                        self.assertEqual(bool(spatial.grad.count_nonzero()), step > 0)
                        self.assertEqual(bool(inputs[1].grad.count_nonzero()), step > 0)
                        self.assertEqual(bool(model.projection.weight.grad.count_nonzero()), step > 0)
                    else:
                        self.assertIsNone(inputs[1].grad)
                        self.assertIsNone(model.projection.weight.grad)
                    for value in (inputs[0], inputs[2], inputs[3]):
                        self.assertIsNone(value.grad)
                    self.assertFalse(output['boxes_unact'].requires_grad)
                    with torch.no_grad():
                        model.content_head.spatial_residual_projection.weight.add_(gradient, alpha=-.1)

    def test_real_decoder_localization_and_classification_train_zero_residual(self):
        torch.manual_seed(27)
        model = DFINEBoundaryScore(
            nn.Identity(), FeatureEncoder(), tiny_decoder(), hidden_dim=8,
            query_pool_size=360, query_evidence_dim=8, checkpoint_strips=False,
            use_query_content=True, content_query_conditioned=True,
            detach_content_evidence=False, content_spatial_mode='centered',
            content_spatial_residual=True,
        ).train()
        self.assertIn('frontend.content_head.spatial_residual_projection.weight', model.state_dict())
        with torch.no_grad():
            model.frontend.content_head.spatial_projection.weight.normal_(std=.2)
            model.frontend.content_head.output_projection.weight.normal_(std=.1)
            model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in model.decoder.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
        for key in ('pred_boxes', 'pred_logits'):
            model.zero_grad(set_to_none=True)
            targets = [{'labels': torch.tensor([1]), 'boxes': torch.tensor([[.5, .5, .2, .2]])}]
            output = model(torch.randn(1, 16, 20, 20), targets)
            F.l1_loss(output[key], torch.full_like(output[key], .3)).backward()
            gradient = model.frontend.content_head.spatial_residual_projection.weight.grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum(), 0)

    def test_rejects_unsupported_content_modes(self):
        for kwargs in ({}, {'content_spatial_mode': 'none'}, {'content_spatial_mode': 'mean'},
                       {'use_query_content': False, 'content_query_conditioned': False},
                       {'content_query_conditioned': False}, {'query_conditioned': True}):
            with self.subTest(kwargs=kwargs):
                options = dict(use_query_content=True, content_query_conditioned=True,
                               content_spatial_mode='centered', content_spatial_residual=True)
                if not kwargs:
                    options = {'content_spatial_residual': True}
                options.update(kwargs)
                with self.assertRaises(ValueError):
                    BoundaryScoreFrontEnd(**options)
        with self.assertRaises(ValueError):
            QueryConditionedContentHead(4, 8, spatial_residual=True)


if __name__ == '__main__':
    unittest.main()
