"""Two content heads reuse one C result and their own decoder-layer samples."""
import copy
import importlib
import importlib.util
import unittest

import torch
from torch import nn

from tests.test_query_boundary_content_live import Layer
from tools.query_boundary_content_live import install_boundary_content


class CountedFrontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, evidence):
        self.calls += 1
        return {'pool': {'selected_boundary_evidence': evidence}}


class TwoLayerDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.frontend = CountedFrontend()
        self.decoder = nn.Module()
        self.decoder.decoder = nn.Module()
        self.decoder.decoder.layers = nn.ModuleList([Layer(), Layer()] + [nn.Identity() for _ in range(4)])
        self.predictor = nn.Linear(256, 4)

    def forward(self, q, values, locations, weights, evidence):
        self.frontend(evidence)
        for index in range(2):
            q = self.decoder.decoder.layers[index](q, values[index], locations[index], weights[index])
        return q, self.predictor(q)


class SecondContentTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.query_boundary_content_second'),
                             'second-layer content integration is missing')
        self.module = importlib.import_module('tools.query_boundary_content_second')
        torch.manual_seed(11)
        torch.set_num_threads(2)

    def inputs(self):
        return (torch.randn(1, 303, 256),
                [[torch.randn(1, 8, 32, 4, requires_grad=True) for _ in range(3)] for _ in range(2)],
                [torch.rand(1, 303, 8, 12, 2) for _ in range(2)],
                [torch.randn(1, 303, 8, 12).softmax(-1) for _ in range(2)],
                torch.randn(1, 300, 4, 3, 32, requires_grad=True))

    def assert_empty(self, bridge):
        self.assertIsNone(bridge._evidence)
        self.assertIsNone(bridge._capture.scale_content)
        self.assertIsNone(bridge._capture.scale_mass)

    def prepare(self):
        model = TwoLayerDetector()
        first = install_boundary_content(model)
        with torch.no_grad():
            for layer in first.head.content_out:
                layer.weight.normal_(std=.03)
        return model, first

    def test_zero_second_head_preserves_existing_method_and_one_c_call(self):
        model, first = self.prepare()
        inputs = self.inputs()
        original = model(*inputs)
        original_state = {key: value.clone() for key, value in model.state_dict().items()}
        second = self.module.install_second_boundary_content(model)
        updated = model(*inputs)
        self.assertEqual(model.frontend.calls, 2)  # One C call per detector forward.
        for before, after in zip(original, updated):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        self.assertEqual(sum(parameter.numel() for parameter in second.head.parameters()), 75936)
        new_keys = set(model.state_dict()) - set(original_state)
        self.assertEqual(len(new_keys), 12)
        self.assertTrue(all(key.startswith('boundary_content_second.head.') for key in new_keys))
        for key, before in original_state.items():
            self.assertTrue(torch.equal(before, model.state_dict()[key]))
        self.assertIs(self.module.install_second_boundary_content(model), second)
        self.assertEqual(len(model.frontend._forward_hooks), 2)
        updated[1][:, -300:].square().mean().backward()
        self.assertGreater(second.head.content_out[0].weight.grad.abs().sum().item(), 0)
        self.assert_empty(first)
        self.assert_empty(second)

    def test_second_head_uses_current_layer_content_and_keeps_dn(self):
        model, first = self.prepare()
        second = self.module.install_second_boundary_content(model)
        with torch.no_grad():
            for layer in second.head.content_out:
                layer.weight.normal_(std=.03)
        inputs = self.inputs()
        captured = {}
        layer2 = model.decoder.decoder.layers[1]

        def capture_input(_module, args):
            captured['input'] = args[0]

        def capture_attention(_module, _args, output):
            captured['attention'] = output
            captured['own_content'] = second._capture.scale_content

        hooks = [layer2.register_forward_pre_hook(capture_input),
                 layer2.cross_attn.register_forward_hook(capture_attention)]
        enabled = model(*inputs)
        native = captured['input'] + captured['attention']
        expected = second.head(native[:, 3:], captured['own_content'][:, 3:], inputs[-1].flatten(2))
        torch.testing.assert_close(enabled[0][:, 3:], expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(enabled[0][:, :3], native[:, :3]))
        for hook in hooks:
            hook.remove()
        second.enabled = False
        disabled = model(*inputs)
        second.enabled = True
        self.assertTrue(torch.equal(enabled[0][:, :3], disabled[0][:, :3]))
        self.assertGreater((enabled[1][:, 3:] - disabled[1][:, 3:]).abs().max().item(), 0)
        (enabled[0] - disabled[0]).square().mean().backward()
        self.assertGreater(inputs[-1].grad.abs().sum().item(), 0)
        self.assertTrue(all(value.grad.abs().sum().item() > 0 for value in inputs[1][1]))
        for bridge in (first, second):
            self.assertGreater(sum(parameter.grad.abs().sum().item() for parameter in bridge.head.parameters()
                                   if parameter.grad is not None), 0)
            self.assert_empty(bridge)

    def test_ema_copy_keeps_two_independent_bridges_and_strict_state(self):
        model, first = self.prepare()
        second = self.module.install_second_boundary_content(model)
        inputs = self.inputs()
        model(*inputs)
        ema = copy.deepcopy(model)
        for index, name in enumerate(('boundary_content', 'boundary_content_second')):
            original, cloned = getattr(model, name), getattr(ema, name)
            self.assertIsNot(original, cloned)
            layer = ema.decoder.decoder.layers[index]
            self.assertIs(layer.cross_attn.ms_deformable_attn_core.__self__, cloned)
            self.assertTrue(all(hook.__self__ is cloned for hook in layer._forward_hooks.values()))
            self.assert_empty(cloned)
        hook_owners = [hook.__self__ for hook in ema.frontend._forward_hooks.values()]
        self.assertEqual(hook_owners, [ema.boundary_content, ema.boundary_content_second])
        with torch.no_grad():
            ema.boundary_content_second.head.content_out[0].weight.fill_(.05)
        expected = ema(*inputs)[0]
        self.assertGreater((model(*inputs)[0] - expected).abs().max().item(), 0)
        self.assertEqual(second.head.content_out[0].weight.count_nonzero().item(), 0)
        restored = TwoLayerDetector()
        self.module.install_second_boundary_content(restored)
        restored.load_state_dict(ema.state_dict(), strict=True)
        torch.testing.assert_close(restored(*inputs)[0], expected, rtol=0, atol=0)
        self.assert_empty(first)
        self.assert_empty(second)


if __name__ == '__main__':
    unittest.main()
