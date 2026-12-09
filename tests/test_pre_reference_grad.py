"""The optional initial-reference link changes gradients, never forward values."""
import inspect
import unittest

import torch

from src.zoo.dfine.dfine_decoder import DFINETransformer
from src.zoo.dfine.dfine_utils import distance2bbox


class PreReferenceGradientTest(unittest.TestCase):
    def make_model(self):
        self.assertIn('pre_reference_grad', inspect.signature(DFINETransformer).parameters)
        torch.manual_seed(19)
        model = DFINETransformer(
            num_classes=3, hidden_dim=16, num_queries=5, feat_channels=[16] * 3,
            feat_strides=[8, 16, 32], num_levels=3, num_layers=2, nhead=4,
            num_points=[3, 3, 3], dim_feedforward=32, num_denoising=4,
            reg_max=8, pre_reference_grad=False,
        )
        with torch.no_grad():
            model.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in model.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
        return model

    def inputs(self):
        features = [torch.randn(1, 16, size, size) for size in (8, 4, 2)]
        targets = [{'labels': torch.tensor([0, 1]),
                    'boxes': torch.tensor([[.3, .4, .1, .15], [.6, .7, .08, .1]])}]
        return features, targets

    def run_model(self, model, features, targets):
        records = []
        torch.manual_seed(29)
        result = model(features, targets, first_sampling_observer=lambda e, p: records.append((e, p)))
        pre = next(p['boxes'] for e, p in records if e == 'pre_boxes')
        return result, pre

    def assert_same_values(self, a, b):
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assert_same_values(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_same_values(x, y)
        else:
            self.assertEqual(a, b)

    def test_training_changes_only_reference_gradient_and_keeps_dn_detached(self):
        model = self.make_model().train()
        features, targets = self.inputs()
        off, pre_off = self.run_model(model, features, targets)
        grad_off, = torch.autograd.grad(off['pred_boxes'].sum(), pre_off, allow_unused=True)
        self.assertIsNone(grad_off)
        iterative_reference_requires_grad = []
        handle = model.query_pos_head.register_forward_pre_hook(
            lambda module, args: iterative_reference_requires_grad.append(args[0].requires_grad)
        )
        model.pre_reference_grad = True
        on, pre_on = self.run_model(model, features, targets)
        handle.remove()
        self.assertEqual(iterative_reference_requires_grad, [False, False])
        self.assert_same_values(off, on)
        # Include denoising final boxes: their initial-reference branch must stay detached.
        loss = on['pred_boxes'].sum() + on['dn_outputs'][-1]['pred_boxes'].sum()
        gradient, = torch.autograd.grad(loss, pre_on)
        n = on['dn_meta']['dn_num_split'][0]
        self.assertGreater(n, 0)
        self.assertEqual(gradient[:, :n].count_nonzero(), 0)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient[:, n:].abs().sum(), 0)
        for output in [on, *on['aux_outputs'], *on['dn_outputs']]:
            self.assertFalse(output['ref_points'].requires_grad)

    def test_training_without_dn_and_evaluation_keep_original_values(self):
        model = self.make_model().train()
        features, _ = self.inputs()
        model.num_denoising = 0
        off, _ = self.run_model(model, features, None)
        model.pre_reference_grad = True
        on, pre = self.run_model(model, features, None)
        self.assert_same_values(off, on)
        gradient, = torch.autograd.grad(on['pred_boxes'].sum(), pre)
        self.assertGreater(gradient.abs().sum(), 0)
        model.eval()
        on, pre = self.run_model(model, features, None)
        gradient, = torch.autograd.grad(on['pred_boxes'].sum(), pre, allow_unused=True)
        self.assertIsNone(gradient)
        model.pre_reference_grad = False
        off, _ = self.run_model(model, features, None)
        self.assert_same_values(off, on)

    def test_isolated_reference_gradient_matches_finite_difference(self):
        points = torch.tensor([[[.35, .6, .1, .2]]], dtype=torch.float64, requires_grad=True)
        distances = torch.tensor([[[.3, -.2, .4, .1]]], dtype=torch.float64)
        weights = torch.tensor([[[1., 2., 3., 4.]]], dtype=torch.float64)
        loss = (distance2bbox(points, distances, 4.) * weights).sum()
        gradient, = torch.autograd.grad(loss, points)
        numerical = torch.zeros_like(points)
        eps = 1e-6
        for index in range(4):
            offset = torch.zeros_like(points)
            offset[..., index] = eps
            plus = (distance2bbox(points.detach() + offset, distances, 4.) * weights).sum()
            minus = (distance2bbox(points.detach() - offset, distances, 4.) * weights).sum()
            numerical[..., index] = (plus - minus) / (2 * eps)
        torch.testing.assert_close(gradient, numerical, rtol=1e-8, atol=1e-8)


if __name__ == '__main__':
    unittest.main()
