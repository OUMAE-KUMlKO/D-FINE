import copy
import importlib
import importlib.util
import unittest

import torch
from torch import nn


class ToyPointHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.content_in = nn.Parameter(torch.randn(2, 2)*.2)
        self.condition = nn.Linear(2, 2)
        self.content_out = nn.Parameter(torch.zeros(2, 2))

    def forward(self, values):
        return torch.tanh(values@self.content_in+self.condition(values))@self.content_out


def toy_model():
    model = nn.Module()
    model.old = nn.Linear(2, 2)
    model.bn = nn.BatchNorm1d(2)
    model.boundary_content = nn.Module()
    model.boundary_content.head = nn.Linear(2, 2)
    model.boundary_content.point_head = ToyPointHead()
    return model


class PointPreflightTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.preflight_query_boundary_point_content'),
                             'point-content short preflight is missing')
        self.module = importlib.import_module('tools.preflight_query_boundary_point_content')
        torch.manual_seed(2)

    def test_only_new_point_head_may_be_absent_from_source(self):
        model = toy_model()
        weights = {key: torch.full_like(value, 2) for key, value in model.state_dict().items()
                   if not key.startswith('boundary_content.point_head.')}
        initial = copy.deepcopy(model.boundary_content.point_head.state_dict())
        added = self.module.restore_retained_weights(model, weights)
        self.assertTrue(added and all(key.startswith('boundary_content.point_head.') for key in added))
        for key, value in weights.items(): self.assertTrue(torch.equal(model.state_dict()[key], value))
        for key, value in initial.items():
            self.assertTrue(torch.equal(model.boundary_content.point_head.state_dict()[key], value))
        missing_old = dict(weights)
        del missing_old['old.weight']
        with self.assertRaises(ValueError): self.module.restore_retained_weights(model, missing_old)
        with self.assertRaises(ValueError): self.module.restore_retained_weights(model, dict(weights, unexpected=torch.ones(1)))

    def test_two_updates_only_change_new_head_and_keep_batchnorm_frozen(self):
        model = toy_model()
        self.module.set_probe_training_mode(model)
        self.assertTrue(model.training)
        self.assertFalse(model.bn.training)
        for name, parameter in model.named_parameters():
            self.assertEqual(parameter.requires_grad, name.startswith('boundary_content.point_head.'))
        before = copy.deepcopy(model.state_dict())
        head = model.boundary_content.point_head
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4)
        values = torch.tensor([[1., 2.], [3., 4.]])
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            prediction = head(model.bn(model.old(values)))
            bbox = (prediction-1).square().mean()
            losses = dict(loss_bbox=bbox, loss_giou=bbox*.2, aux=bbox*.5)
            norm = self.module.final_localization_gradient(losses, head.content_out, scale=8.)
            self.assertGreater(norm, 0)
            sum(losses.values()).backward()
            self.assertGreater(self.module.gradient_norm([head.content_out]), 0)
            if step == 0:
                self.assertEqual(self.module.gradient_norm([head.content_in]), 0)
            else:
                self.assertGreater(self.module.gradient_norm([head.content_in]), 0)
                self.assertGreater(self.module.gradient_norm(head.condition.parameters()), 0)
            optimizer.step()
        for key, value in before.items():
            if not key.startswith('boundary_content.point_head.'):
                self.assertTrue(torch.equal(model.state_dict()[key], value), key)


if __name__ == '__main__':
    unittest.main()
