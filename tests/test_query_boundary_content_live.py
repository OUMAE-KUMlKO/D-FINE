"""The live reconstruction must survive EMA copying and leave DN untouched."""
import copy
import functools
import importlib
import importlib.util
from pathlib import Path
import unittest

import torch
from torch import nn


def native_core():
    path = Path(__file__).resolve().parents[1] / 'output/g5_final_sampling_long40_20261128/source/src/zoo/dfine/utils.py'
    spec = importlib.util.spec_from_file_location('boundary_live_native_utils', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return functools.partial(module.deformable_attention_core_func_v2, method='default')


class Frontend(nn.Module):
    def forward(self, evidence):
        return {'pool': {'selected_boundary_evidence': evidence}}


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.method = 'default'
        self.embed_dim, self.num_heads, self.head_dim = 256, 8, 32
        self.num_points_list = [3, 6, 3]
        self.ms_deformable_attn_core = native_core()

    def forward(self, values, locations, weights):
        return self.ms_deformable_attn_core(values, [(2, 2)]*3, locations, weights, [3, 6, 3])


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


class LiveContentTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.query_boundary_content_live'),
                             'live boundary integration is missing')
        self.module = importlib.import_module('tools.query_boundary_content_live')
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def inputs(self):
        return (torch.randn(1, 303, 256),
                [torch.randn(1, 8, 32, 4, requires_grad=True) for _ in range(3)],
                torch.rand(1, 303, 8, 12, 2),
                torch.randn(1, 303, 8, 12).softmax(-1),
                torch.randn(1, 300, 4, 3, 32, requires_grad=True))

    def assert_empty(self, bridge):
        self.assertIsNone(bridge._evidence)
        self.assertIsNone(bridge._capture.scale_content)
        self.assertIsNone(bridge._capture.scale_mass)

    def test_zero_start_dn_and_prebox_then_live_gradient(self):
        model = Detector()
        inputs = self.inputs()
        original = model(*inputs)
        before = set(model.state_dict())
        bridge = self.module.install_boundary_content(model)
        updated = model(*inputs)
        for expected, actual in zip(original, updated):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in bridge.head.parameters()), 75936)
        self.assertTrue(all(key.startswith('boundary_content.head.') for key in set(model.state_dict())-before))
        self.assert_empty(bridge)
        updated[1][:, -300:].square().mean().backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in bridge.head.parameters()
                               if p.grad is not None), 0)
        with torch.no_grad():
            for projection in bridge.head.content_out:
                projection.weight.normal_(std=.03)
        for value in inputs[1]:
            value.grad = None
        inputs[-1].grad = None
        enabled = model(*inputs)
        bridge.enabled = False
        disabled = model(*inputs)
        self.assertTrue(torch.equal(enabled[0][:, :3], disabled[0][:, :3]))
        self.assertTrue(torch.equal(enabled[1][:, :3], disabled[1][:, :3]))
        self.assertGreater((enabled[0][:, 3:] - disabled[0][:, 3:]).abs().max().item(), 0)
        self.assertGreater((enabled[1][:, 3:] - disabled[1][:, 3:]).abs().max().item(), 0)
        # The new branch alone must propagate into E and existing sampled content.
        (enabled[0]-disabled[0]).square().mean().backward()
        self.assertGreater(inputs[-1].grad.abs().sum().item(), 0)
        self.assertTrue(all(value.grad.abs().sum().item() > 0 for value in inputs[1]))
        self.assert_empty(bridge)

    def test_ema_deepcopy_before_and_after_forward_owns_its_hooks(self):
        model = Detector()
        bridge = self.module.install_boundary_content(model)
        inputs = self.inputs()
        for after_forward in (False, True):
            if after_forward:
                model(*inputs)
            copied = copy.deepcopy(model)
            clone = copied.boundary_content
            self.assertIsNot(clone, bridge)
            self.assertIs(copied.decoder.decoder.layers[0].cross_attn.ms_deformable_attn_core.__self__, clone)
            self.assertTrue(all(hook.__self__ is clone for hook in copied.frontend._forward_hooks.values()))
            self.assertTrue(all(hook.__self__ is clone for hook in copied.decoder.decoder.layers[0]._forward_hooks.values()))
            with torch.no_grad():
                clone.head.content_out[0].weight.fill_(.05)
            source_result = model(*inputs)[0]
            clone_result = copied(*inputs)[0]
            self.assertGreater((source_result-clone_result).abs().max().item(), 0)
            self.assertEqual(torch.count_nonzero(bridge.head.content_out[0].weight).item(), 0)
            self.assert_empty(bridge)
            self.assert_empty(clone)
            self.assertTrue(clone.last_stats['dn_exact'])
            self.assertEqual(clone.last_stats['dn_queries'], 3)
        restored = Detector()
        self.module.install_boundary_content(restored)
        restored.load_state_dict(copied.state_dict(), strict=True)
        torch.testing.assert_close(restored(*inputs)[0], clone_result, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
