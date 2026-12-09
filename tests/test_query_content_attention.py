"""Actual sampled-content weighting preserves the frozen native attention core."""
import copy
import importlib
import importlib.util
import math
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'output/g5_final_sampling_long40_20261128/source/src'


def frozen_decoder():
    # Keep the frozen classes independent of any live src imports in other tests.
    name = '_content_attention_frozen'
    for suffix, directory in (('', FROZEN), ('.zoo', FROZEN / 'zoo'),
                              ('.zoo.dfine', FROZEN / 'zoo/dfine')):
        if name + suffix not in sys.modules:
            package = ModuleType(name + suffix)
            package.__path__ = [str(directory)]
            sys.modules[name + suffix] = package
    return importlib.import_module(name + '.zoo.dfine.dfine_decoder')


class SampleContentAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.assertIsNotNone(importlib.util.find_spec('tools.query_content_attention'),
                             'sampled-content attention helper is missing')
        self.helper = importlib.import_module('tools.query_content_attention')
        self.native = frozen_decoder()

    def model(self):
        model = nn.Module()
        model.decoder = nn.Module()
        model.decoder.decoder = nn.Module()
        layers = []
        for _ in range(2):
            layer = nn.Module()
            layer.cross_attn = self.native.MSDeformableAttention(
                embed_dim=256, num_heads=8, num_levels=3, num_points=[3, 6, 3])
            layers.append(layer)
        model.decoder.decoder.layers = nn.ModuleList(layers)
        return model

    def inputs(self, queries=303):
        shapes = [(4, 4), (2, 2), (1, 1)]
        values = [torch.randn(1, 8, 32, h * w) for h, w in shapes]
        query = torch.randn(1, queries, 256)
        locations = torch.rand(1, queries, 8, 12, 2) * .8 + .1
        weights = torch.randn(1, queries, 8, 12).softmax(-1)
        return query, values, shapes, locations, weights

    def test_only_parameter_zero_identity_dn_mass_and_bound(self):
        head = self.helper.SampleContentMatchHead()
        self.assertEqual(list(head.state_dict()), ['bilinear'])
        self.assertEqual(tuple(head.bilinear.shape), (8, 32, 32))
        query, _, _, _, weights = self.inputs()
        sampled = torch.randn(8, 32, 303, 12)
        self.assertTrue(torch.equal(head(query, sampled, weights), weights))
        with torch.no_grad():
            head.bilinear.normal_(std=.2)
        changed = head(query, sampled, weights)
        self.assertTrue(torch.equal(changed[:, :3], weights[:, :3]))
        torch.testing.assert_close(changed.sum(-1), weights.sum(-1), atol=2e-7, rtol=2e-7)
        ratio = changed[:, 3:] / weights[:, 3:]
        self.assertTrue((ratio >= math.exp(-1.) - 1e-6).all())
        self.assertTrue((ratio <= math.exp(1.) + 1e-6).all())
        self.assertLessEqual(head.last_stats['bias_abs_max'].item(), .5)
        self.assertTrue(all(not value.requires_grad for value in head.last_stats.values()))

    def test_same_query_and_coordinates_respond_to_actual_sampled_content(self):
        head = self.helper.SampleContentMatchHead()
        with torch.no_grad():
            head.bilinear.normal_(std=.08)
        query, _, _, _, weights = self.inputs(300)
        sampled = torch.randn(8, 32, 300, 12)
        first = head(query, sampled, weights)
        changed = sampled.clone()
        changed[..., 0] *= -1
        second = head(query, changed, weights)
        self.assertFalse(torch.equal(first, second))

    def test_zero_native_output_and_value_location_gradients_are_exact(self):
        model = self.model()
        head = self.helper.install_content_match(model)
        attention = model.decoder.decoder.layers[0].cross_attn
        attention.content_match_enabled = True
        query, values, shapes, locations, weights = self.inputs()
        values = [value.requires_grad_() for value in values]
        locations.requires_grad_()
        native = self.native.deformable_attention_core_func_v2(
            values, shapes, locations, weights, [3, 6, 3])
        attention._content_match_query = query
        output = attention.ms_deformable_attn_core(values, shapes, locations, weights, [3, 6, 3])
        self.assertTrue(torch.equal(output, native))
        projection = torch.randn(256, 4)
        final_loss = (output @ projection).square().mean()
        native_loss = (native @ projection).square().mean()
        native_gradients = torch.autograd.grad(native_loss, [*values, locations], retain_graph=True)
        gradients = torch.autograd.grad(final_loss, [*values, locations, head.bilinear])
        for actual, expected in zip(gradients[:-1], native_gradients):
            self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.isfinite(gradients[-1]).all())
        self.assertGreater(gradients[-1].abs().sum().item(), 0.)

    def test_frozen_forward_zero_exact_autocast_and_three_grid_samples(self):
        model = self.model()
        self.helper.install_content_match(model)
        attention = model.decoder.decoder.layers[0].cross_attn
        self.assertFalse(attention.content_match_enabled)
        self.assertFalse(hasattr(model.decoder.decoder.layers[1].cross_attn, 'content_match_head'))
        query, values, shapes, _, _ = self.inputs()
        references = torch.rand(1, 303, 1, 4) * .5 + .2
        for use_amp in (False, True):
            with self.subTest(autocast=use_amp), torch.autocast('cpu', dtype=torch.bfloat16, enabled=use_amp):
                attention.content_match_enabled = False
                native = attention(query, references, values, shapes)
                attention.content_match_enabled = True
                with patch.object(F, 'grid_sample', wraps=F.grid_sample) as sample:
                    output = attention(query=query, reference_points=references,
                                       value=values, value_spatial_shapes=shapes)
                self.assertEqual(sample.call_count, 3)
                self.assertTrue(torch.equal(output, native))
        self.assertIsNone(attention._content_match_query)

    def test_deepcopy_uses_its_own_head_and_preserves_dn_output(self):
        model = self.model()
        self.helper.install_content_match(model)
        attention = model.decoder.decoder.layers[0].cross_attn
        attention.content_match_enabled = True
        query, values, shapes, _, _ = self.inputs()
        references = torch.rand(1, 303, 1, 4) * .5 + .2
        native = attention(query, references, values, shapes)
        copied = copy.deepcopy(model).decoder.decoder.layers[0].cross_attn
        with torch.no_grad():
            copied.content_match_head.bilinear.normal_(std=.1)
        changed = copied(query, references, values, shapes)
        self.assertTrue(torch.equal(native[:, :3], changed[:, :3]))
        self.assertFalse(torch.equal(native[:, 3:], changed[:, 3:]))
        self.assertTrue(torch.equal(native, attention(query, references, values, shapes)))
        self.assertEqual(attention.content_match_head.bilinear.count_nonzero().item(), 0)

    def test_installer_rejects_non_native_layout(self):
        model = self.model()
        model.decoder.decoder.layers[0].cross_attn.num_points_list = [4, 4, 4]
        with self.assertRaisesRegex(ValueError, '3, 6, 3'):
            self.helper.install_content_match(model)

    def test_uses_query_with_position_and_localization_gradient_with_frozen_upstream(self):
        model = self.model()
        layer = self.native.TransformerDecoderLayer(
            d_model=256, n_head=8, n_levels=3, n_points=[3, 6, 3], dim_feedforward=32)
        model.decoder.decoder.layers[0] = layer
        model.requires_grad_(False)
        head = self.helper.install_content_match(model)
        layer.cross_attn.content_match_enabled = True
        query, values, shapes, _, _ = self.inputs(300)
        position = torch.randn_like(query)
        references = torch.rand(1, 300, 1, 4) * .5 + .2
        normalized, observed = [], []
        layer.norm1.register_forward_hook(lambda module, args, output: normalized.append(output))
        head.register_forward_pre_hook(lambda module, args: observed.append(args[0]))
        output = layer(query, references, values, shapes, query_pos_embed=position)
        self.assertTrue(torch.equal(observed[0], normalized[0] + position))
        predicted_boxes = (output @ torch.randn(256, 4)).sigmoid()
        localization_loss = F.l1_loss(predicted_boxes, torch.rand_like(predicted_boxes))
        localization_loss.backward()
        self.assertTrue(torch.isfinite(head.bilinear.grad).all())
        self.assertGreater(head.bilinear.grad.abs().sum().item(), 0.)
        self.assertTrue(all(parameter.grad is None for name, parameter in model.named_parameters()
                            if not name.endswith('content_match_head.bilinear')))


if __name__ == '__main__':
    unittest.main()
