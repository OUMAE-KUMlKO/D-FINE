import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector
from tools.c_center_information import (CenterInformationHead, CenterInformationContext,
    install_center_information_head, sample_projected_centers)


class CenterInformationTest(unittest.TestCase):
    def test_pixel_center_sampling_and_feature_detach(self):
        feature = torch.tensor([[[[1., 2.], [3., 4.]]]], requires_grad=True)
        centers = torch.tensor([[[.25, .25], [.75, .75]]], requires_grad=True)
        points = sample_projected_centers(feature, centers)
        self.assertEqual(points.tolist(), [[[1.], [4.]]])
        self.assertFalse(points.requires_grad)

    def test_real_head_size_zero_initialization_and_point_gradient(self):
        torch.manual_seed(2)
        head = CenterInformationHead()
        self.assertEqual(sum(p.numel() for p in head.parameters()), 10305)
        inputs = [torch.randn(1, 5, requires_grad=True), torch.randn(1, 5, 32, requires_grad=True),
                  torch.randn(1, 5, 256, requires_grad=True), torch.randn(1, 5, 32, requires_grad=True)]
        scores = head(*inputs)
        self.assertTrue(torch.equal(scores, inputs[0]))
        scores.square().sum().backward()
        self.assertTrue(all(value.grad is None for value in inputs))
        with torch.no_grad():
            head.projection[-1].weight.add_(-.01*head.projection[-1].weight.grad)
        head.zero_grad()
        head(*inputs).square().sum().backward()
        self.assertGreater(float(head.projection[0].weight.grad[:, -32:].norm()), 0.)

    def test_original_projection_reused_one_extra_sample_and_off_exact(self):
        torch.manual_seed(3)
        model = TinyPoolDetector().requires_grad_(False)
        baseline = model()
        head = install_center_information_head(model)
        with CenterInformationContext(model) as context:
            for mode in ('anchor', 'center'):
                context.mode = mode
                with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                    output = model()
                    self.assertEqual(sampling.call_count, 2)
                for key in ('pred_logits', 'pred_boxes'):
                    self.assertTrue(torch.equal(output[key], baseline[key]))
                stats = context.statistics()
                self.assertEqual(stats['original_projection_calls'], 1)
                self.assertEqual(stats['extra_grid_sample_calls'], 1)
                self.assertEqual(stats['point_samples'], 400)
                self.assertTrue(torch.equal(head(*context.inputs()), context.actual_scores))
            with torch.no_grad():
                head.projection[-1].weight.copy_(torch.linspace(-3., 3., 32)[None])
            model()
            selected = context.pool['selected_local']
            for key, field in (('content', 'memory'), ('boxes_unact', 'coarse_unact')):
                value = context.pool[field]
                expected = value.gather(1, selected[..., None].expand(-1, -1, value.shape[-1]))
                self.assertTrue(torch.equal(context.output[key], expected))
                self.assertFalse(context.output[key].requires_grad)
            raw = context.raw_evidence
            expected = raw.gather(1, selected[..., None].expand(-1, -1, raw.shape[-1]))
            self.assertTrue(torch.equal(expected, context.pool['selected_boundary_evidence'].flatten(2)))
            head.enabled = False
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                restored = model()
                self.assertEqual(sampling.call_count, 1)
            for key in ('pred_logits', 'pred_boxes'):
                self.assertTrue(torch.equal(restored[key], baseline[key]))
        self.assertEqual(len(model.frontend.projection._forward_hooks), 0)

    def test_equal_anchor_and_box_centers_give_identical_inputs(self):
        torch.manual_seed(3)
        model = TinyPoolDetector().requires_grad_(False)
        with torch.no_grad():
            model.bbox.weight.zero_()
            model.bbox.bias.zero_()
        head = install_center_information_head(model)
        with torch.no_grad():
            head.projection[-1].weight.fill_(.2)
        with CenterInformationContext(model, mode='anchor') as context:
            first = model()
            points = context.point_features.clone()
            context.mode = 'center'
            second = model()
            self.assertTrue(torch.equal(points, context.point_features))
            self.assertEqual(context.anchor_to_coarse_distance_sum, 0.)
            for key in ('pred_logits', 'pred_boxes'):
                self.assertTrue(torch.equal(first[key], second[key]))


if __name__ == '__main__':
    unittest.main()
