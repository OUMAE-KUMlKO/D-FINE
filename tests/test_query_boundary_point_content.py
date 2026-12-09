"""Point residuals reuse native reads and preserve the trained single-layer head."""
import copy
import importlib
import importlib.util
import unittest
from unittest import mock

import torch
from torch import nn
from torch.nn import functional as F

from tools.query_boundary_content import CapturingAttentionCore
from tools.query_boundary_content_live import install_boundary_content


class Frontend(nn.Module):
    def forward(self, evidence):
        return {'pool': {'selected_boundary_evidence': evidence}}


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.method = 'default'
        self.embed_dim, self.num_heads, self.head_dim = 256, 8, 32
        self.num_points_list = [3, 6, 3]
        self.ms_deformable_attn_core = CapturingAttentionCore()

    def forward(self, values, locations, weights):
        return self.ms_deformable_attn_core(values, [(2, 2)] * 3, locations, weights, [3, 6, 3])


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross_attn = Attention()

    def forward(self, q, values, locations, weights):
        return q + self.cross_attn(values, locations, weights)


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.frontend = Frontend()
        self.decoder = nn.Module()
        self.decoder.decoder = nn.Module()
        self.decoder.decoder.layers = nn.ModuleList([Layer()] + [nn.Identity() for _ in range(5)])
        self.pre_box = nn.Linear(256, 4)

    def forward(self, q, values, locations, weights, evidence):
        self.frontend(evidence)
        content = self.decoder.decoder.layers[0](q, values, locations, weights)
        return content, self.pre_box(content)


class BoundaryPointContentTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.query_boundary_point_content'),
                             'point-content integration is missing')
        self.module = importlib.import_module('tools.query_boundary_point_content')
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def inputs(self, queries=303):
        return (torch.randn(1, queries, 256),
                [torch.randn(1, 8, 32, 4, requires_grad=True) for _ in range(3)],
                torch.rand(1, queries, 8, 12, 2) * 1.4 - .2,
                torch.randn(1, queries, 8, 12).softmax(-1),
                torch.randn(1, 300, 4, 3, 32, requires_grad=True))

    def assert_empty(self, bridge):
        self.assertIsNone(bridge._evidence)
        for field in ('scale_content', 'scale_mass', 'points', 'attention_weights'):
            self.assertIsNone(getattr(bridge._capture, field))

    def test_core_preserves_native_output_scales_and_three_grid_reads(self):
        _, values, locations, weights, _ = self.inputs(9)
        native, actual = CapturingAttentionCore(), self.module.PointCapturingAttentionCore()
        expected = native(values, [(2, 2)] * 3, locations, weights, [3, 6, 3])
        with mock.patch.object(F, 'grid_sample', wraps=F.grid_sample) as sampler:
            result = actual(values, [(2, 2)] * 3, locations, weights, [3, 6, 3])
        self.assertEqual(sampler.call_count, 3)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
        torch.testing.assert_close(actual.scale_content, native.scale_content, atol=0, rtol=0)
        torch.testing.assert_close(actual.scale_mass, native.scale_mass, atol=0, rtol=0)
        self.assertEqual(actual.points.shape, (1, 9, 8, 12, 32))
        self.assertIs(actual.attention_weights, weights)
        reconstructed = (actual.points * weights[..., None]).sum(-2).flatten(-2)
        torch.testing.assert_close(reconstructed, expected, atol=1e-6, rtol=1e-6)

    def test_zero_point_head_preserves_trained_old_head_and_dn(self):
        baseline = Detector()
        old = install_boundary_content(baseline)
        with torch.no_grad():
            for output in old.head.content_out:
                output.weight.normal_(std=.03)
        model = Detector()
        bridge = self.module.install_boundary_point_content(model)
        additions = set(model.state_dict()) - set(baseline.state_dict())
        self.assertTrue(additions)
        self.assertTrue(all(key.startswith('boundary_content.point_head.') for key in additions))
        model.load_state_dict({**model.state_dict(), **baseline.state_dict()}, strict=True)
        self.assertEqual(sum(p.numel() for p in bridge.point_head.parameters()), 45312)
        self.assertEqual(torch.count_nonzero(bridge.point_head.content_out).item(), 0)
        inputs = self.inputs()
        for mode in ('point', 'pooled'):
            bridge.point_head.aggregation_order = mode
            for amp in (False, True):
                with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
                    expected, result = baseline(*inputs), model(*inputs)
                for a, b in zip(expected, result):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
        bridge.point_head.aggregation_order = 'point'
        with torch.no_grad():
            bridge.point_head.content_out.normal_(std=.03)
        enabled = model(*inputs)
        bridge.point_enabled = False
        disabled = model(*inputs)
        for a, b in zip(enabled, disabled):
            torch.testing.assert_close(a[:, :3], b[:, :3], atol=0, rtol=0)
        self.assertGreater((enabled[0][:, 3:] - disabled[0][:, 3:]).abs().max().item(), 0)
        bridge.point_enabled, bridge.enabled, old.enabled = True, False, False
        for a, b in zip(model(*inputs), baseline(*inputs)):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertTrue(bridge.last_stats['dn_exact'])
        self.assertEqual(bridge.last_stats['native_grid_sample_calls'], 3)
        self.assert_empty(bridge)
        with self.assertRaises(ValueError):
            self.module.install_boundary_point_content(baseline)

    def test_nonlinearity_distinguishes_equal_means_and_zero_points_stay_zero(self):
        head = self.module.BoundaryPointContentReconstruction()
        q, e = torch.randn(1, 1, 256), torch.randn(1, 1, 384)
        weights = torch.full((1, 1, 8, 12), 1 / 12)
        points = torch.zeros(1, 1, 8, 12, 32)
        with torch.no_grad():
            head.content_out.normal_(std=.1)
        torch.testing.assert_close(head(q, points, weights, e), torch.zeros_like(q), atol=0, rtol=0)
        with torch.no_grad():
            for parameter in head.parameters(): parameter.zero_()
            head.content_in[0, 0, 0, 0] = 1
            head.content_out[0, 0, 0, 0] = 1
        different = points.clone()
        different[0, 0, 0, 0, :2] = torch.tensor([1., -1.])
        different[0, 0, 0, 1] = -different[0, 0, 0, 0]
        torch.testing.assert_close((different * weights[..., None]).sum(-2),
                                   (points * weights[..., None]).sum(-2), atol=0, rtol=0)
        self.assertGreater(head(q, different, weights, e).abs().max().item(), .01)
        self.assertEqual(head(q, points, weights, e).count_nonzero().item(), 0)
        head.aggregation_order = 'pooled'
        torch.testing.assert_close(head(q, different, weights, e), head(q, points, weights, e), atol=0, rtol=0)

    def test_aggregation_mode_preserves_parameters_and_state(self):
        head = self.module.BoundaryPointContentReconstruction()
        self.assertEqual(getattr(head, 'aggregation_order', None), 'point')
        initial = copy.deepcopy(head.state_dict())
        head.aggregation_order = 'pooled'
        self.assertEqual(sum(p.numel() for p in head.parameters()), 45312)
        self.assertEqual(initial.keys(), head.state_dict().keys())
        for key, value in head.state_dict().items():
            torch.testing.assert_close(value, initial[key], atol=0, rtol=0)
        clone = self.module.BoundaryPointContentReconstruction()
        clone.load_state_dict(head.state_dict(), strict=True)
        self.assertEqual(clone.aggregation_order, 'point')

    def test_pooled_agrees_for_single_or_identical_points_and_zero_mass_is_safe(self):
        head = self.module.BoundaryPointContentReconstruction()
        with torch.no_grad(): head.content_out.normal_(std=.1)
        q, e = torch.randn(1, 2, 256), torch.randn(1, 2, 384)
        random_points = torch.randn(1, 2, 8, 12, 32)
        single_weights = torch.zeros(1, 2, 8, 12)
        single_weights[..., 0], single_weights[..., 3], single_weights[..., 9] = .2, .3, .5
        identical_points = torch.cat([
            torch.randn(1, 2, 8, 1, 32).expand(-1, -1, -1, count, -1)
            for count in (3, 6, 3)], dim=-2)
        weights = torch.randn(1, 2, 8, 12).softmax(-1)
        for points, attention in ((random_points, single_weights), (identical_points, weights)):
            head.aggregation_order = 'point'
            expected = head(q, points, attention, e)
            head.aggregation_order = 'pooled'
            torch.testing.assert_close(head(q, points, attention, e), expected, atol=2e-6, rtol=1e-5)
        zero_weights = torch.zeros_like(weights, requires_grad=True)
        result = head(q, random_points, zero_weights, e)
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(result, torch.zeros_like(q), atol=0, rtol=0)
        result.sum().backward()
        self.assertTrue(torch.isfinite(zero_weights.grad).all())

    def test_two_steps_reach_output_then_condition_input_and_live_sources(self):
        head = self.module.BoundaryPointContentReconstruction()
        q = torch.randn(1, 3, 256, requires_grad=True)
        e = torch.randn(1, 3, 384, requires_grad=True)
        points = torch.randn(1, 3, 8, 12, 32, requires_grad=True)
        weights = torch.randn(1, 3, 8, 12).softmax(-1).requires_grad_()
        target = torch.randn_like(q)
        optimizer = torch.optim.SGD(head.parameters(), lr=.05)
        (head(q, points, weights, e) * target).sum().backward()
        self.assertGreater(head.content_out.grad.abs().sum().item(), 0)
        self.assertEqual(head.content_in.grad.abs().sum().item(), 0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        for source in (q, e, points, weights): source.grad = None
        (head(q, points, weights, e) * target).sum().backward()
        for name, parameter in head.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
        for source in (q, e, points, weights):
            self.assertGreater(source.grad.abs().sum().item(), 0)

    def test_ema_deepcopy_owns_bound_hooks_and_clears_all_caches(self):
        model = Detector()
        bridge = self.module.install_boundary_point_content(model)
        inputs = self.inputs()
        for after_forward in (False, True):
            if after_forward: model(*inputs)
            copied = copy.deepcopy(model)
            clone = copied.boundary_content
            self.assertIsNot(clone, bridge)
            self.assertIs(copied.decoder.decoder.layers[0].cross_attn.ms_deformable_attn_core.__self__, clone)
            for module in (copied.frontend, copied.decoder.decoder.layers[0]):
                self.assertTrue(all(hook.__self__ is clone for hook in module._forward_hooks.values()))
            self.assertNotEqual(clone.point_head.content_out.data_ptr(), bridge.point_head.content_out.data_ptr())
            with torch.no_grad(): clone.point_head.content_out.normal_(std=.03)
            source_result, clone_result = model(*inputs), copied(*inputs)
            self.assertGreater((source_result[0]-clone_result[0]).abs().max().item(), 0)
            self.assert_empty(bridge)
            self.assert_empty(clone)
            self.assertTrue(clone.last_stats['dn_exact'])
        restored = Detector()
        self.module.install_boundary_point_content(restored)
        restored.load_state_dict(copied.state_dict(), strict=True)
        torch.testing.assert_close(restored(*inputs)[0], clone_result[0], atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
