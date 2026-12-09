"""Unpooled tangent residuals add only a zero-start first-layer coordinate term."""
import inspect
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_sampling import BoundaryFirstSamplingHead
from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd, DFINEBoundaryScore
from src.zoo.dfine.dfine_criterion import DFINECriterion
from src.zoo.dfine.dfine_decoder import DFINETransformer
from src.zoo.dfine.matcher import HungarianMatcher
from tests.test_boundary_first_sampling import Pyramid


class TangentSamplingTest(unittest.TestCase):
    def make_model(self, tangent=True):
        self.assertIn('first_sampling_tangent_detail', inspect.signature(DFINEBoundaryScore).parameters)
        torch.manual_seed(32)
        decoder = DFINETransformer(
            num_classes=4, hidden_dim=16, num_queries=300, feat_channels=[16] * 3,
            feat_strides=[8, 16, 32], num_levels=3, num_layers=6, nhead=8,
            num_points=[3, 6, 3], dim_feedforward=32, num_denoising=4,
        )
        model = DFINEBoundaryScore(
            nn.Identity(), Pyramid(), decoder, hidden_dim=8, query_pool_size=360,
            checkpoint_strips=False, first_sampling=True,
            first_sampling_tangent_detail=tangent,
        )
        with torch.no_grad():
            model.first_sampling_head.projection.weight.normal_(std=.01)
            model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in model.decoder.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
        return model

    def test_head_adds_55296_zero_parameters_before_original_tanh_and_off_is_exact(self):
        self.assertIn('tangent_detail', inspect.signature(BoundaryFirstSamplingHead).parameters)
        old = BoundaryFirstSamplingHead()
        head = BoundaryFirstSamplingHead(tangent_detail=True)
        with torch.no_grad():
            old.projection.weight.normal_(std=.03)
        loaded = head.load_state_dict(old.state_dict(), strict=False)
        self.assertEqual(loaded.missing_keys, ['tangent_projection.weight'])
        self.assertEqual(loaded.unexpected_keys, [])
        self.assertEqual(head.tangent_projection.weight.shape, (48, 1152))
        self.assertEqual(head.tangent_projection.weight.count_nonzero(), 0)
        self.assertEqual(sum(p.numel() for p in head.parameters())
                         - sum(p.numel() for p in old.parameters()), 55296)
        self.assertFalse(head.tangent_norm.elementwise_affine)
        self.assertIsNone(head.tangent_projection.bias)
        evidence = torch.randn(2, 5, 4, 3, 32)
        residual = torch.randn(2, 5, 4, 3, 3, 32)
        torch.testing.assert_close(head(evidence, tangent_detail=residual), old(evidence), rtol=0, atol=0)
        with torch.no_grad():
            head.tangent_projection.weight.normal_(std=.01)
        actual = head(evidence, tangent_detail=residual)
        expected = 2 * torch.tanh(old.projection(old.norm(evidence.flatten(2)))
                                 + head.tangent_projection(head.tangent_norm(residual.flatten(2))))
        torch.testing.assert_close(actual.flatten(2), expected, rtol=0, atol=0)
        self.assertGreater((actual - old(evidence)).abs().sum(), 0)
        self.assertLessEqual(actual.abs().max(), 2)
        head.tangent_enabled = False
        torch.testing.assert_close(head(evidence, tangent_detail=residual), old(evidence), rtol=0, atol=0)

    def test_frontend_exports_selected_samples_and_valid_from_one_grid_sample(self):
        self.assertIn('export_boundary_spatial', inspect.signature(BoundaryScoreFrontEnd).parameters)
        torch.manual_seed(7)
        frontend = BoundaryScoreFrontEnd(
            hidden_dim=16, num_classes=4, pool_size=360,
            export_boundary_evidence=True, export_boundary_spatial=True)
        with torch.no_grad():
            frontend.delta_projection.weight.normal_(std=.2)
        feature = torch.randn(1, 16, 20, 20, requires_grad=True)
        memory = torch.randn(1, 400, 16)
        bbox, score = nn.Linear(16, 4), nn.Linear(16, 4)
        captured = []
        original = frontend._structured_boundary_evidence
        def record(*args, **kwargs):
            result = original(*args, **kwargs)
            captured.append(result)
            return result
        with patch.object(frontend, '_structured_boundary_evidence', side_effect=record), \
             patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sample:
            result = frontend(memory, score(memory), torch.randn(1, 400, 4), feature,
                              bbox, score, [[20, 20]])
        self.assertEqual(sample.call_count, 1)
        self.assertEqual(len(captured), 1)
        pool = result['pool']
        selected = pool['selected_local']
        for key, values in zip(('selected_boundary_evidence', 'selected_boundary_samples',
                                'selected_boundary_valid'), captured[0]):
            expected = values.flatten(2).gather(1, selected[..., None].expand(-1, -1, values.flatten(2).shape[-1]))
            torch.testing.assert_close(pool[key].flatten(2), expected, rtol=0, atol=0)
        self.assertEqual(pool['selected_boundary_samples'].shape, (1, 300, 4, 3, 3, 32))
        self.assertEqual(pool['selected_boundary_valid'].dtype, torch.bool)
        self.assertTrue(pool['selected_boundary_samples'].requires_grad)

    def test_zero_model_matches_original_six_layers_and_uses_centered_masked_residual(self):
        old, model = self.make_model(False).eval(), self.make_model().eval()
        loaded = model.load_state_dict(old.state_dict(), strict=False)
        self.assertEqual(loaded.missing_keys, ['first_sampling_head.tangent_projection.weight'])
        self.assertEqual(loaded.unexpected_keys, [])
        images = torch.randn(1, 16, 160, 192)
        events, old_events, pool, head_inputs = [], [], {}, []
        model.first_sampling_observer = lambda e, p: events.append((e, p))
        old.first_sampling_observer = lambda e, p: old_events.append((e, p))
        handles = [model.frontend.register_forward_hook(lambda m, args, out: pool.update(out['pool'])),
                   model.first_sampling_head.register_forward_pre_hook(
                       lambda m, args, kwargs: head_inputs.append(kwargs['tangent_detail']), with_kwargs=True)]
        with torch.no_grad():
            expected, actual = old(images), model(images)
        for handle in handles:
            handle.remove()
        for key in expected:
            torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
        before = [p['boxes'] for e, p in old_events if e == 'layer_boxes']
        after = [p['boxes'] for e, p in events if e == 'layer_boxes']
        self.assertEqual(len(after), 6)
        for a, b in zip(before, after):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        inputs = next(p for e, p in events if e == 'sampling_input')
        expected_residual = (pool['selected_boundary_samples']
                             - pool['selected_boundary_evidence'].unsqueeze(3))
        expected_residual *= pool['selected_boundary_valid'][..., None]
        self.assertIs(inputs['tangent_detail'], head_inputs[0])
        torch.testing.assert_close(inputs['tangent_detail'], expected_residual, rtol=0, atol=0)
        self.assertNotIn('tangent_detail', next(p for e, p in old_events if e == 'sampling_input'))
        for key in ('evidence', 'content', 'boxes_unact', 'selected_indices', 'delta_pixels'):
            torch.testing.assert_close(inputs[key], next(p for e, p in old_events if e == 'sampling_input')[key],
                                       rtol=0, atol=0)

    def test_nonzero_tangent_only_changes_first_level_locations_and_preserves_weights_dn(self):
        model = self.make_model().train()
        with torch.no_grad():
            model.first_sampling_head.tangent_projection.weight.normal_(std=.01)
        images = torch.randn(1, 16, 160, 192)
        targets = [{'labels': torch.tensor([0, 1]),
                    'boxes': torch.tensor([[.3, .4, .1, .15], [.6, .7, .08, .1]])}]
        events, offsets = [], []
        model.first_sampling_observer = lambda e, p: events.append((e, p))
        handles = [layer.cross_attn.register_forward_pre_hook(
            lambda m, args, kwargs: offsets.append(kwargs['first_sampling_offsets']), with_kwargs=True)
                   for layer in model.decoder.decoder.layers]
        with torch.no_grad():
            torch.manual_seed(41)
            on = model(images, targets)
            on_events = events.copy()
            events.clear()
            model.first_sampling_head.tangent_enabled = False
            torch.manual_seed(41)
            off = model(images, targets)
        for handle in handles:
            handle.remove()
        self.assertIsNotNone(offsets[0])
        self.assertEqual(offsets[1:6], [None] * 5)
        before = next(p for e, p in events if e == 'first_attention')
        after = next(p for e, p in on_events if e == 'first_attention')
        torch.testing.assert_close(before['attention_weights'], after['attention_weights'], rtol=0, atol=0)
        torch.testing.assert_close(before['locations'][..., 3:, :], after['locations'][..., 3:, :], rtol=0, atol=0)
        self.assertGreater((before['locations'][..., :3, :] - after['locations'][..., :3, :]).abs().sum(), 0)
        n = on['dn_meta']['dn_num_split'][0]
        self.assertGreater(n, 0)
        torch.testing.assert_close(before['locations'][:, :n], after['locations'][:, :n], rtol=0, atol=0)
        self.assertGreater((on['pred_boxes'] - off['pred_boxes']).abs().sum(), 0)

    def test_real_pre_first_final_losses_reach_zero_tangent_weight(self):
        model = self.make_model().train()
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name == 'first_sampling_head.tangent_projection.weight')
        images = torch.randn(1, 16, 160, 192)
        targets = [{'labels': torch.tensor([0, 1]),
                    'boxes': torch.tensor([[.3, .4, .1, .15], [.6, .7, .08, .1]])}]
        criterion = DFINECriterion(
            HungarianMatcher({'cost_class': 2, 'cost_bbox': 5, 'cost_giou': 2}),
            {'loss_bbox': 5, 'loss_giou': 2}, ['boxes'], num_classes=4)
        losses = criterion(model(images, targets), targets)
        for suffix in ('_pre', '_aux_0', ''):
            gradient, = torch.autograd.grad(losses['loss_bbox' + suffix] + losses['loss_giou' + suffix],
                                            model.first_sampling_head.tangent_projection.weight, retain_graph=True)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum(), 0)

    def test_all_invalid_samples_produce_zero_finite_residual_and_finite_gradient(self):
        model = self.make_model().train()
        with torch.no_grad():
            model.first_sampling_head.tangent_projection.weight.normal_(std=.01)
        records = {}
        model.first_sampling_observer = lambda event, payload: records.update({event: payload})
        original_grid = model.frontend._boundary_grid
        def invalid_grid(*args, **kwargs):
            grid, valid = original_grid(*args, **kwargs)
            return grid, torch.zeros_like(valid)
        images = torch.randn(1, 16, 160, 192)
        model.decoder.num_denoising = 0
        with patch.object(model.frontend, '_boundary_grid', side_effect=invalid_grid):
            output = model(images)
        residual = records['sampling_input']['tangent_detail']
        self.assertEqual(residual.count_nonzero(), 0)
        self.assertTrue(torch.isfinite(output['pred_boxes']).all())
        gradient, = torch.autograd.grad(output['pred_boxes'].sum(), model.first_sampling_head.tangent_projection.weight)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertEqual(gradient.count_nonzero(), 0)


if __name__ == '__main__':
    unittest.main()
