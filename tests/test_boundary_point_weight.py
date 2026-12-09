"""Boundary evidence redistributes first-layer stride-8 mass without moving points."""
import importlib
import inspect
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import DFINEBoundaryScore
from src.zoo.dfine.dfine_criterion import DFINECriterion
from src.zoo.dfine.dfine_decoder import DFINETransformer, MSDeformableAttention
from src.zoo.dfine.matcher import HungarianMatcher
from tests.test_boundary_first_sampling import Pyramid


class BoundaryPointWeightTest(unittest.TestCase):
    def make_model(self, weighting=True, first=True):
        self.assertIn('first_weighting', inspect.signature(DFINEBoundaryScore).parameters)
        torch.manual_seed(32)
        decoder = DFINETransformer(
            num_classes=4, hidden_dim=16, num_queries=300, feat_channels=[16] * 3,
            feat_strides=[8, 16, 32], num_levels=3, num_layers=6, nhead=8,
            num_points=[3, 6, 3], dim_feedforward=32, num_denoising=4,
        )
        model = DFINEBoundaryScore(
            nn.Identity(), Pyramid(), decoder, hidden_dim=8, query_pool_size=360,
            query_evidence_dim=32, checkpoint_strips=False,
            first_sampling=first, first_weighting=weighting,
        )
        with torch.no_grad():
            model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in model.decoder.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
            if model.first_sampling_head is not None:
                model.first_sampling_head.projection.weight.normal_(std=.01)
        return model

    def test_head_has_only_9216_zero_parameters_and_bounded_bias(self):
        module = importlib.import_module('src.zoo.dfine.boundary_sampling')
        self.assertTrue(hasattr(module, 'BoundaryFirstWeightHead'))
        head = module.BoundaryFirstWeightHead()
        evidence = torch.randn(2, 7, 4, 3, 32)
        result = head(evidence)
        self.assertEqual(result.shape, (2, 7, 8, 3))
        self.assertEqual(result.count_nonzero(), 0)
        self.assertEqual(set(head.state_dict()), {'projection.weight'})
        self.assertEqual(sum(p.numel() for p in head.parameters()), 9216)
        self.assertFalse(head.norm.elementwise_affine)
        self.assertIsNone(head.projection.bias)
        with torch.no_grad():
            head.projection.weight.normal_(std=10)
        self.assertLessEqual(head(evidence).abs().max(), 2)

    def make_attention(self, dtype):
        self.assertIn('first_weight_bias', inspect.signature(MSDeformableAttention.forward).parameters)
        torch.manual_seed(7)
        attention = MSDeformableAttention(16, 8, 3, [3, 6, 3]).to(dtype=dtype)
        with torch.no_grad():
            attention.attention_weights.weight.normal_(std=.2)
        query = torch.randn(1, 5, 16, dtype=dtype)
        refs = torch.rand(1, 5, 1, 4, dtype=dtype)
        values = tuple(torch.randn(1, 8, 2, h * w, dtype=dtype)
                       for h, w in ((8, 8), (4, 4), (2, 2)))
        # CPU grid_sample needs float32; preserve the actual half softmax/reweight path.
        if dtype != torch.float32:
            core = attention.ms_deformable_attn_core
            attention.ms_deformable_attn_core = lambda value, shapes, locations, weights, points: core(
                tuple(v.float() for v in value), shapes, locations.float(), weights.float(), points)
        if dtype == torch.float16:
            # This CPU build also lacks half linear/softmax; their outputs stay half.
            forward, linear, softmax = attention.forward, F.linear, F.softmax
            def cpu_half_forward(*args, **kwargs):
                with patch.object(F, 'linear', side_effect=lambda x, w, b=None: linear(
                        x.float(), w.float(), b.float() if b is not None else None).to(x.dtype)), \
                     patch.object(F, 'softmax', side_effect=lambda x, dim: softmax(x.float(), dim).to(x.dtype)):
                    return forward(*args, **kwargs)
            attention.forward = cpu_half_forward
        return attention, query, refs, values

    def test_zero_bias_is_exact_in_fp32_and_half_without_cutting_gradient(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                attention, query, refs, values = self.make_attention(dtype)
                records = []
                observe = lambda event, data: records.append(data)
                native = attention(query, refs, values, [[8, 8], [4, 4], [2, 2]],
                                   first_sampling_observer=observe)
                bias = torch.zeros(1, 5, 8, 3, dtype=dtype, requires_grad=True)
                result = attention(query, refs, values, [[8, 8], [4, 4], [2, 2]],
                                   first_weight_bias=bias, first_sampling_observer=observe)
                torch.testing.assert_close(native, result, rtol=0, atol=0)
                torch.testing.assert_close(records[0]['attention_weights'], records[1]['attention_weights'],
                                           rtol=0, atol=0)
                gradient, = torch.autograd.grad(result.square().sum(), bias)
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.abs().sum(), 0)

    def test_reweight_preserves_locations_other_levels_and_mass_with_zero_mass_safe(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for zero_mass in (False, True):
                with self.subTest(dtype=dtype, zero_mass=zero_mass):
                    attention, query, refs, values = self.make_attention(dtype)
                    if zero_mass:
                        with torch.no_grad():
                            attention.attention_weights.weight.zero_()
                            attention.attention_weights.bias.reshape(8, 12)[:, :3] = -1000
                    bias = torch.tensor([-2., .5, 2.], dtype=dtype).expand(1, 5, 8, 3).clone()
                    bias.requires_grad_()
                    offsets = torch.full((1, 5, 8, 3, 2), .001, dtype=dtype)
                    records = []
                    observe = lambda event, data: records.append(data)
                    native = attention(query, refs, values, [[8, 8], [4, 4], [2, 2]],
                                       first_sampling_offsets=offsets, first_sampling_observer=observe)
                    result = attention(query, refs, values, [[8, 8], [4, 4], [2, 2]],
                                       first_sampling_offsets=offsets, first_weight_bias=bias,
                                       first_sampling_observer=observe)
                    before, after = records
                    old, new = before['attention_weights'], after['attention_weights']
                    self.assertIs(after['first_weight_bias'], bias)
                    torch.testing.assert_close(old, after['original_attention_weights'], rtol=0, atol=0)
                    torch.testing.assert_close(before['locations'], after['locations'], rtol=0, atol=0)
                    torch.testing.assert_close(old[..., 3:], new[..., 3:], rtol=0, atol=0)
                    tolerance = {torch.float32: 2e-7, torch.float16: 2e-4, torch.bfloat16: 2e-3}[dtype]
                    torch.testing.assert_close(old[..., :3].float().sum(-1), new[..., :3].float().sum(-1),
                                               rtol=0, atol=tolerance)
                    self.assertTrue(torch.isfinite(result).all())
                    gradient, = torch.autograd.grad(result.square().sum(), bias)
                    self.assertTrue(torch.isfinite(gradient).all())
                    if zero_mass:
                        self.assertEqual(new[..., :3].count_nonzero(), 0)
                        torch.testing.assert_close(native, result, rtol=0, atol=0)
                    else:
                        self.assertGreater((old[..., :3] - new[..., :3]).abs().sum(), 0)
                        self.assertGreater(gradient.abs().sum(), 0)

    def test_zero_head_matches_original_all_six_layers_and_reuses_evidence(self):
        original = self.make_model(weighting=False).eval()
        model = self.make_model().eval()
        loaded = model.load_state_dict(original.state_dict(), strict=False)
        self.assertEqual(loaded.missing_keys, ['first_weight_head.projection.weight'])
        self.assertEqual(loaded.unexpected_keys, [])
        self.assertEqual(sum(p.numel() for p in model.parameters())
                         - sum(p.numel() for p in original.parameters()), 9216)
        self.assertIsNone(model.first_sampling_head.query_projection)
        self.assertIsNone(model.second_sampling_head)
        images = torch.randn(1, 16, 160, 192)
        original_events, events, evidence_inputs = [], [], []
        original.first_sampling_observer = lambda e, p: original_events.append((e, p))
        model.first_sampling_observer = lambda e, p: events.append((e, p))
        handles = [head.register_forward_pre_hook(lambda m, args: evidence_inputs.append(args[0]))
                   for head in (model.first_sampling_head, model.first_weight_head)]
        with torch.no_grad():
            expected = original(images)
            with patch.object(model.frontend, '_structured_boundary_evidence',
                              wraps=model.frontend._structured_boundary_evidence) as sample:
                actual = model(images)
        for handle in handles:
            handle.remove()
        self.assertEqual(sample.call_count, 1)
        self.assertIs(evidence_inputs[0], evidence_inputs[1])
        self.assertNotIn('weight_bias', original_events[0][1])
        self.assertEqual(events[0][1]['weight_bias'].count_nonzero(), 0)
        for key in expected:
            torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
        old_layers = [p['boxes'] for e, p in original_events if e == 'layer_boxes']
        new_layers = [p['boxes'] for e, p in events if e == 'layer_boxes']
        self.assertEqual(len(new_layers), 6)
        for expected, actual in zip(old_layers, new_layers):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, '[Ff]irst.*sampling'):
            self.make_model(first=False)

    def test_nonzero_bias_only_enters_layer_zero_and_dn_stays_native(self):
        model = self.make_model().train()
        with torch.no_grad():
            model.first_weight_head.projection.weight.normal_(std=.02)
        images = torch.randn(1, 16, 160, 192)
        targets = [{'labels': torch.tensor([0, 1]),
                    'boxes': torch.tensor([[.3, .4, .1, .15], [.6, .7, .08, .1]])}]
        events, per_layer = [], []
        model.first_sampling_observer = lambda e, p: events.append((e, p))
        handles = [layer.cross_attn.register_forward_pre_hook(
            lambda m, args, kwargs: per_layer.append(kwargs.get('first_weight_bias')),
            with_kwargs=True) for layer in model.decoder.decoder.layers]
        with torch.no_grad():
            torch.manual_seed(41)
            on = model(images, targets)
            on_events = events.copy()
            events.clear()
            model.first_weight_enabled = False
            torch.manual_seed(41)
            off = model(images, targets)
        for handle in handles:
            handle.remove()
        self.assertIsNotNone(per_layer[0])
        self.assertEqual(per_layer[1:6], [None] * 5)
        inputs = next(p for e, p in on_events if e == 'sampling_input')
        off_inputs = next(p for e, p in events if e == 'sampling_input')
        self.assertEqual(off_inputs['weight_bias'].count_nonzero(), 0)
        for key in ('evidence', 'content', 'boxes_unact', 'selected_indices', 'delta_pixels'):
            torch.testing.assert_close(inputs[key], off_inputs[key], rtol=0, atol=0)
        attn = next(p for e, p in on_events if e == 'first_attention')
        off_attn = next(p for e, p in events if e == 'first_attention')
        n = on['dn_meta']['dn_num_split'][0]
        self.assertGreater(n, 0)
        self.assertEqual(attn['first_weight_bias'][:, :n].count_nonzero(), 0)
        torch.testing.assert_close(attn['first_weight_bias'][:, n:], inputs['weight_bias'], rtol=0, atol=0)
        torch.testing.assert_close(attn['locations'], off_attn['locations'], rtol=0, atol=0)
        torch.testing.assert_close(attn['attention_weights'][:, :n],
                                   attn['original_attention_weights'][:, :n], rtol=0, atol=0)
        torch.testing.assert_close(attn['attention_weights'][..., 3:],
                                   attn['original_attention_weights'][..., 3:], rtol=0, atol=0)
        self.assertGreater((on['pred_boxes'] - off['pred_boxes']).abs().sum(), 0)

    def test_real_pre_first_final_localization_losses_reach_zero_head(self):
        model = self.make_model().train()
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name == 'first_weight_head.projection.weight')
        images = torch.randn(1, 16, 160, 192)
        targets = [{'labels': torch.tensor([0, 1]),
                    'boxes': torch.tensor([[.3, .4, .1, .15], [.6, .7, .08, .1]])}]
        criterion = DFINECriterion(
            HungarianMatcher({'cost_class': 2, 'cost_bbox': 5, 'cost_giou': 2}),
            {'loss_bbox': 5, 'loss_giou': 2}, ['boxes'], num_classes=4)
        output = model(images, targets)
        losses = criterion(output, targets)
        for suffix in ('_pre', '_aux_0', ''):
            with self.subTest(output=suffix):
                loss = losses['loss_bbox' + suffix] + losses['loss_giou' + suffix]
                gradient, = torch.autograd.grad(loss, model.first_weight_head.projection.weight,
                                                retain_graph=True)
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.abs().sum(), 0)


if __name__ == '__main__':
    unittest.main()
