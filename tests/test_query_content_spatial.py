"""Ordered along-edge evidence changes content while preserving C selection."""
import inspect
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd, DFINEBoundaryScore
from tests.test_boundary_score_model import FeatureEncoder, tiny_decoder


def spatial_case(mode='none', detach=False):
    torch.manual_seed(45)
    frontend = BoundaryScoreFrontEnd(
        hidden_dim=16, num_classes=4, pool_size=360, evidence_dim=8,
        use_query_content=True, content_query_conditioned=True,
        detach_content_evidence=detach, content_spatial_mode=mode,
    )
    with torch.no_grad():
        frontend.delta_projection.weight.normal_(std=.2)
        frontend.content_head.output_projection.weight.normal_(std=.1)
        frontend.content_head.query_gate.weight.normal_(std=.1)
    memory = torch.randn(1, 400, 16, requires_grad=True)
    feature = torch.randn(1, 16, 20, 20, requires_grad=True)
    logits = torch.randn(1, 400, 4, requires_grad=True)
    anchors = torch.randn(1, 400, 4, requires_grad=True)
    bbox_head, score_head = nn.Linear(16, 4), nn.Linear(16, 4)

    def run(model):
        return model(memory, logits, anchors, feature, bbox_head, score_head, [[20, 20]])

    return frontend, run, (memory, feature, logits, anchors, bbox_head, score_head)


def with_spatial(old, mode, detach=False):
    model = BoundaryScoreFrontEnd(
        hidden_dim=16, num_classes=4, pool_size=360, evidence_dim=8,
        use_query_content=True, content_query_conditioned=True,
        detach_content_evidence=detach, content_spatial_mode=mode,
    )
    loaded = model.load_state_dict(old.state_dict(), strict=False)
    assert loaded.missing_keys == ['content_head.spatial_projection.weight']
    assert not loaded.unexpected_keys
    return model


class SpatialContentTests(unittest.TestCase):
    def test_opt_in_shape_and_original_state_compatibility(self):
        for cls in (BoundaryScoreFrontEnd, DFINEBoundaryScore):
            self.assertIn('content_spatial_mode', inspect.signature(cls).parameters)
            self.assertEqual(inspect.signature(cls).parameters['content_spatial_mode'].default, 'none')
        torch.manual_seed(8)
        old = BoundaryScoreFrontEnd(use_query_content=True, content_query_conditioned=True)
        for mode in ('mean', 'centered'):
            torch.manual_seed(8)
            model = BoundaryScoreFrontEnd(use_query_content=True, content_query_conditioned=True,
                                          content_spatial_mode=mode)
            head = model.content_head
            self.assertEqual(head.spatial_projection.weight.shape, (32, 1152))
            self.assertIsNone(head.spatial_projection.bias)
            self.assertEqual(head.spatial_projection.weight.count_nonzero(), 0)
            self.assertEqual(sum(p.numel() for p in head.parameters()), 30272 + 36864)
            self.assertEqual(set(model.state_dict()) - set(old.state_dict()),
                             {'content_head.spatial_projection.weight'})
            for key, value in old.state_dict().items():
                torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
        for kwargs in ({'content_spatial_mode': 'bad'},
                       {'content_spatial_mode': 'mean'},
                       {'content_spatial_mode': 'centered', 'use_query_content': True},
                       {'content_spatial_mode': 'mean', 'use_query_content': True,
                        'content_query_conditioned': True, 'query_conditioned': True}):
            with self.assertRaises(ValueError):
                BoundaryScoreFrontEnd(**kwargs)

    def test_zero_projection_reproduces_trained_content_and_one_sample(self):
        old, run, _ = spatial_case()
        reference = run(old)
        self.assertGreater(reference['pool']['content_delta'].abs().sum(), 0)
        for mode in ('mean', 'centered'):
            model = with_spatial(old, mode)
            with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sample:
                actual = run(model)
            self.assertEqual(sample.call_count, 1)
            for key in ('content', 'boxes_unact', 'enc_logits', 'enc_boxes'):
                torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)
            for key, value in reference['pool'].items():
                torch.testing.assert_close(actual['pool'][key], value, rtol=0, atol=0)
            self.assertEqual(actual['pool']['content_spatial_evidence'].shape, (1, 300, 288))
            self.assertFalse(actual['boxes_unact'].requires_grad)

    def test_sample_return_preserves_original_mean_and_invalid_mask(self):
        model, _, _ = spatial_case('centered')
        features = torch.randn(1, 16, 20, 20)
        boxes = torch.tensor([[[.5, .5, .4, .4], [.5, -.1, .2, .4], [3., 3., .2, .2]]])
        old_mean = model._structured_boundary_evidence(features, boxes, (160, 160))
        mean, samples, valid = model._structured_boundary_evidence(
            features, boxes, (160, 160), return_samples=True)
        torch.testing.assert_close(mean, old_mean, rtol=0, atol=0)
        self.assertEqual(samples.shape, (1, 3, 4, 3, 3, 8))
        self.assertEqual(valid.shape, (1, 3, 4, 3, 3))
        self.assertEqual(samples.masked_select(~valid[..., None]).count_nonzero(), 0)
        self.assertFalse(valid[:, 2].any())
        self.assertEqual(mean[:, 2].count_nonzero(), 0)

    def test_centered_forward_masks_invalid_and_single_valid_points(self):
        model, run, _ = spatial_case('centered')
        valid = torch.ones(1, 360, 4, 3, 3, dtype=torch.bool)
        valid[:, :, 0] = False
        valid[:, :, 1, :2] = False
        valid[:, :, 2, 0] = False
        samples = torch.randn(1, 360, 4, 3, 3, 8) * valid[..., None]
        mean = samples.sum(3) / valid.sum(3).clamp(min=1)[..., None]
        with patch.object(model, '_structured_boundary_evidence', return_value=(mean, samples, valid)):
            actual = run(model)
        selected = actual['pool']['selected_local']
        expected = ((samples - mean.unsqueeze(3)) * valid[..., None]).flatten(2)
        expected = expected.gather(1, selected[..., None].expand(-1, -1, expected.shape[-1]))
        spatial = actual['pool']['content_spatial_evidence']
        torch.testing.assert_close(spatial, expected, rtol=0, atol=0)
        shaped = spatial.reshape(1, 300, 4, 3, 3, 8)
        self.assertEqual(shaped[:, :, :2].count_nonzero(), 0)
        self.assertEqual(shaped[:, :, 2, 0].count_nonzero(), 0)
        self.assertGreater(shaped[:, :, 2:].abs().sum(), 0)

    def test_same_mean_reordered_samples_only_change_spatial_model_content(self):
        old, run, _ = spatial_case()
        mean = torch.arange(96, dtype=torch.float32).reshape(1, 1, 4, 3, 8).expand(1, 360, -1, -1, -1)
        offsets = torch.tensor([-2., 0., 2.]).reshape(1, 1, 1, 3, 1, 1)
        samples = mean.unsqueeze(3) + offsets
        valid = torch.ones(1, 360, 4, 3, 3, dtype=torch.bool)
        for mode in ('mean', 'centered'):
            model = with_spatial(old, mode)
            with torch.no_grad():
                model.content_head.spatial_projection.weight.normal_(std=.1)
            results = []
            for evidence in (samples, samples.flip(3)):
                with patch.object(model, '_structured_boundary_evidence',
                                  return_value=(mean, evidence, valid)):
                    results.append(run(model))
            for key in ('enc_logits', 'boxes_unact'):
                torch.testing.assert_close(results[0][key], results[1][key], rtol=0, atol=0)
            torch.testing.assert_close(results[0]['pool']['selected_local'],
                                       results[1]['pool']['selected_local'], rtol=0, atol=0)
            if mode == 'mean':
                torch.testing.assert_close(results[0]['content'], results[1]['content'], rtol=0, atol=0)
            else:
                self.assertGreater((results[0]['content'] - results[1]['content']).abs().max(), 1e-5)

    def test_zero_projection_gets_gradient_and_then_opens_spatial_input(self):
        for detach in (False, True):
            model, run, inputs = spatial_case('centered', detach)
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
                gradient = model.content_head.spatial_projection.weight.grad
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.abs().sum(), 0)
                if not detach:
                    self.assertEqual(bool(spatial.grad.count_nonzero()), step > 0)
                    self.assertGreater(inputs[1].grad.abs().sum(), 0)
                else:
                    self.assertIsNone(inputs[1].grad)
                for value in (inputs[0], inputs[2], inputs[3]):
                    self.assertIsNone(value.grad)
                with torch.no_grad():
                    model.content_head.spatial_projection.weight.add_(gradient, alpha=-.1)

    def test_real_decoder_localization_and_classification_reach_new_projection(self):
        torch.manual_seed(27)
        model = DFINEBoundaryScore(
            nn.Identity(), FeatureEncoder(), tiny_decoder(), hidden_dim=8,
            query_pool_size=360, query_evidence_dim=8, checkpoint_strips=False,
            use_query_content=True, content_query_conditioned=True,
            detach_content_evidence=False, content_spatial_mode='centered',
        ).train()
        with torch.no_grad():
            model.frontend.content_head.output_projection.weight.normal_(std=.1)
            model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in model.decoder.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
        for key in ('pred_boxes', 'pred_logits'):
            model.zero_grad(set_to_none=True)
            targets = [{'labels': torch.tensor([1]), 'boxes': torch.tensor([[.5, .5, .2, .2]])}]
            output = model(torch.randn(1, 16, 20, 20), targets)
            F.l1_loss(output[key], torch.full_like(output[key], .3)).backward()
            gradient = model.frontend.content_head.spatial_projection.weight.grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum(), 0)


if __name__ == '__main__':
    unittest.main()
