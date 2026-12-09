"""Verify training supervision changes space without changing its sample cohort."""
import importlib
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from tools.query_instance_features import instance_feature_loss
from tools.query_instance_projection import install_projection


class ProjectionRunnerTests(unittest.TestCase):
    def fixture(self, arm):
        runner = importlib.import_module('tools.train_query_projection_pair')
        model = nn.Module()
        install_projection(model)
        model.query_projection_arm = arm
        torch.manual_seed(7)
        features = SimpleNamespace(early=torch.randn(1, 2, 256, requires_grad=True),
                                   late=torch.randn(1, 2, 256, requires_grad=True))
        boxes = torch.tensor([[[.2, .5, .1, .1], [.6, .5, .1, .1]]])
        clean = dict(pred_boxes=boxes, pred_logits=torch.tensor([[[3., -3.], [3., -3.]]]),
                     pre_outputs=dict(pred_boxes=boxes.clone()))
        targets = [dict(boxes=boxes[0].clone(), labels=torch.tensor([0, 0]))]
        indices = [(torch.arange(2), torch.arange(2))]
        assignments = dict(early=indices, final=indices)
        return runner, model, features, clean, targets, assignments

    def test_direct_is_identical_to_original_loss_and_never_uses_head(self):
        r, model, features, clean, targets, assignments = self.fixture('direct')
        handle = model.instance_projection.register_forward_hook(
            lambda *args: self.fail('Direct supervision must not use the projection'))
        total, count, stats, raw_stats = r.supervision_for(model, features, clean, targets, assignments)
        expected = instance_feature_loss(features.early, features.late, clean['pre_outputs'],
            clean, targets, assignments['early'], assignments['final'])
        torch.testing.assert_close(total, expected[0], atol=0, rtol=0)
        self.assertEqual(count, 2)
        self.assertIs(stats, raw_stats)
        total.backward()
        self.assertIsNone(features.late.grad)
        self.assertTrue(all(p.grad is None for p in model.instance_projection.parameters()))
        handle.remove()

    def test_projected_supervision_keeps_native_diagnostics_and_live_receiver_gradient(self):
        r, model, features, clean, targets, assignments = self.fixture('projected')
        total, count, stats, raw_stats = r.supervision_for(model, features, clean, targets, assignments)
        native = instance_feature_loss(features.early, features.late, clean['pre_outputs'],
            clean, targets, assignments['early'], assignments['final'])
        self.assertEqual(count, native[1])
        for key, value in raw_stats.items():
            torch.testing.assert_close(value, native[2][key], atol=0, rtol=0)
            self.assertFalse(value.requires_grad)
        self.assertNotEqual(float(total), float(native[0]))
        total.backward()
        self.assertGreater(float(features.early.grad.norm()), 0)
        self.assertIsNone(features.late.grad)
        for parameter in model.instance_projection.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.norm()), 0)

    def test_empty_cohort_preserves_all_head_gradient_paths(self):
        r, model, features, clean, targets, assignments = self.fixture('projected')
        clean['pre_outputs']['pred_boxes'][..., :2] = 0
        total, count, stats, raw_stats = r.supervision_for(model, features, clean, targets, assignments)
        self.assertEqual(count, 0)
        self.assertEqual(total, 0)
        total.backward()
        for parameter in model.instance_projection.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.equal(parameter.grad, torch.zeros_like(parameter)))


if __name__ == '__main__':
    unittest.main()
