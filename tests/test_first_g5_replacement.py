"""First-G5 bypass must preserve the other layers and the checkpoint protocol."""
import unittest
from unittest import mock

import torch
from torch import nn

from src.zoo.dfine.all_layer_strip import LayerStripHeads


class FakeHead(nn.Module):
    calls = 0

    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, feature, query, box, size, distribution):
        self.calls += 1
        corners = distribution['pred_corners']
        return {'calibrated_corners': (corners + 1).unflatten(-1, (4, -1)),
                'refinement_mask': torch.ones(corners.shape[:2], dtype=torch.bool)}


class FirstG5BypassTests(unittest.TestCase):
    def make(self):
        with mock.patch('src.zoo.dfine.all_layer_strip.StripProbabilityHead', FakeHead):
            module = LayerStripHeads(6)
        corners = torch.randn(1, 5, 12, requires_grad=True)
        args = (torch.randn(1, 2, 2, 2), torch.randn(1, 5, 2), torch.rand(1, 5, 4),
                (640, 640), {'num_denoising': 2, 'pred_corners': corners,
                            'ref_points': torch.rand(1, 5, 4), 'up': torch.tensor(1.),
                            'reg_scale': torch.tensor(1.)})
        return module, corners, args

    def test_default_enabled_and_only_ordinary_queries_refined(self):
        module, corners, args = self.make()
        self.assertTrue(module.first_layer_enabled)
        result = module(0, *args)
        torch.testing.assert_close(result[:, :2], corners[:, :2], rtol=0, atol=0)
        torch.testing.assert_close(result[:, 2:], corners[:, 2:] + 1, rtol=0, atol=0)

    def test_bypass_skips_sampling_and_preserves_corner_gradient(self):
        module, corners, args = self.make()
        module.first_layer_enabled = False
        result = module(0, *args, checkpoint_strips=True)
        self.assertIs(result, corners)
        self.assertEqual(module.heads[0].calls, 0)
        result.sum().backward()
        torch.testing.assert_close(corners.grad, torch.ones_like(corners), rtol=0, atol=0)

    def test_bypass_does_not_disable_other_layers_or_change_state_keys(self):
        module, corners, args = self.make()
        keys = set(module.state_dict())
        module.first_layer_enabled = False
        result = module(1, *args)
        self.assertEqual(module.heads[1].calls, 1)
        torch.testing.assert_close(result[:, 2:], corners[:, 2:] + 1, rtol=0, atol=0)
        self.assertEqual(keys, set(module.state_dict()))


class ReplacementProtocolTests(unittest.TestCase):
    def make(self):
        model = nn.Module()
        model.first_sampling_head = nn.Module()
        model.first_sampling_head.projection = nn.Linear(384, 48, bias=False)
        model.decoder = nn.Module()
        model.decoder.decoder = nn.Module()
        model.decoder.decoder.layers = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
        model.refiner = nn.Module()
        model.refiner.heads = nn.ModuleList([nn.Linear(2, 2) for _ in range(6)])
        model.refiner.first_layer_enabled = True
        return model

    def test_both_arms_select_identical_existing_parameters(self):
        from tools.first_g5_replacement import configure_trainable, set_arm
        model = self.make()
        original = {k: v.clone() for k, v in model.state_dict().items()}
        expected = {'first_sampling_head.projection.weight',
                    'decoder.decoder.layers.0.weight', 'decoder.decoder.layers.0.bias'}
        for arm in ('control', 'replacement'):
            set_arm(model, arm)
            self.assertEqual(set(configure_trainable(model)), expected)
            self.assertEqual(model.refiner.first_layer_enabled, arm == 'control')
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, original[key], rtol=0, atol=0)

    def test_checkpoint_restores_structural_switch_and_raw_metrics(self):
        from tools.first_g5_replacement import load_experiment_state
        model = self.make()
        checkpoint = dict(checkpoint_role='first_g5_replacement', arm='replacement',
                          first_g5_enabled=False, model=model.state_dict(),
                          raw_metrics={'coco_eval_bbox': [0.3] * 12})
        result = load_experiment_state(model, checkpoint)
        self.assertFalse(model.refiner.first_layer_enabled)
        self.assertEqual(result, checkpoint['raw_metrics'])
        checkpoint['first_g5_enabled'] = True
        with self.assertRaises(ValueError):
            load_experiment_state(model, checkpoint)


if __name__ == '__main__':
    unittest.main()
