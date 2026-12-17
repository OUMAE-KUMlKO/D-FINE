import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector


class CoarseBoundaryGeometryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.model = TinyPoolDetector().requires_grad_(False)
        self.model.decoder = nn.Module()
        self.model.decoder.enc_bbox_head = self.model.bbox
        self.model.decoder.enc_score_head = self.model.score
        self.model.frontend.export_boundary_spatial = True

    def test_zero_preserves_complete_frontend_return_and_native_sampling(self):
        from tools.c_coarse_boundary_geometry import CoarseBoundaryGeometryContext, CoarseBoundaryGeometryHead
        observed = []
        handle = self.model.frontend.register_forward_hook(lambda _module, _args, output: observed.append(output))
        original = self.model()
        original_front = observed[-1]
        handle.remove()
        head = CoarseBoundaryGeometryHead(evidence_dim=4)
        self.assertEqual(sum(p.numel() for p in CoarseBoundaryGeometryHead().parameters()), 1540)
        with CoarseBoundaryGeometryContext(self.model, head) as context:
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                current = self.model()
                self.assertEqual(sampling.call_count, 1)
            self.assertEqual(original_front.keys(), context.output.keys())
            for key, value in original_front.items():
                if key == 'pool':
                    self.assertEqual(value.keys(), context.pool.keys())
                    for name, tensor in value.items():
                        self.assertTrue(torch.equal(tensor, context.pool[name]), name)
                else:
                    self.assertTrue(torch.equal(value, context.output[key]), key)
            for key in ('pred_logits', 'pred_boxes'):
                self.assertTrue(torch.equal(original[key], current[key]), key)
            self.assertFalse(context.output['boxes_unact'].requires_grad)
            self.assertTrue(torch.equal(context.geometry['actual_delta_pixels'],
                                        torch.zeros_like(context.geometry['actual_delta_pixels'])))
            evidence, unact, image_wh = context.inputs()
            self.assertEqual(evidence.shape, (1, 400, 48))
            self.assertEqual(unact.shape, (1, 400, 4))
            self.assertTrue(torch.equal(image_wh, torch.tensor([160., 160.])))
            self.assertFalse(any(value.requires_grad for value in (evidence, unact, image_wh)))

    def test_nonzero_changes_only_geometry_preserves_detach_and_off_restores(self):
        from tools.c_coarse_boundary_geometry import CoarseBoundaryGeometryContext, CoarseBoundaryGeometryHead
        head = CoarseBoundaryGeometryHead(evidence_dim=4)
        with torch.no_grad():
            head.readout.bias.copy_(torch.tensor([.2, -.2, .1, -.1]))
        with CoarseBoundaryGeometryContext(self.model, head) as context:
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                self.model()
                self.assertEqual(sampling.call_count, 1)
            self.assertFalse(torch.equal(context.pool['boxes'], context.original_pool['boxes']))
            for key, value in context.original_pool.items():
                if key != 'boxes':
                    self.assertTrue(torch.equal(value, context.pool[key]), key)
            for key in ('content', 'enc_logits'):
                self.assertTrue(torch.equal(context.original_output[key], context.output[key]))
            selected = context.pool['selected_local']
            expected = context.geometry['unact'].gather(1, selected[..., None].expand(-1, -1, 4))
            self.assertTrue(torch.equal(expected, context.output['boxes_unact']))
            self.assertFalse(context.output['boxes_unact'].requires_grad)
            self.assertTrue(torch.equal(context.geometry['boxes'], context.output['enc_boxes']))
            context.enabled = False
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                self.model()
                self.assertEqual(sampling.call_count, 1)
            self.assertIsNone(context.geometry)
            self.assertIs(context.output, context.original_output)
            self.assertTrue(torch.equal(context.pool['boxes'], context.original_pool['boxes']))

    def test_extreme_offsets_tiny_boxes_and_image_edges_remain_bounded(self):
        from tools.c_coarse_boundary_geometry import CoarseBoundaryGeometryHead
        head = CoarseBoundaryGeometryHead(evidence_dim=1, normal=1)
        base = torch.tensor([[[1e-7, 1-1e-7, .01, .02], [.5, .5, 1e-7, 1e-7],
                              [.999, .001, .99, .99], [.5, .5, .1, .1]]])
        unact = torch.logit(base)
        evidence = torch.zeros(1, 4, 4)
        image_wh = torch.tensor([640., 480.])
        clamped_seen = False
        for bias in ([100., -100., 100., -100.], [-100., 100., -100., 100.], [-100.] * 4):
            with torch.no_grad():
                head.readout.bias.copy_(torch.tensor(bias))
            result = head(evidence, unact, image_wh)
            self.assertTrue(bool(result['valid'].all()))
            self.assertTrue(bool(torch.isfinite(result['boxes']).all()))
            self.assertTrue(bool(torch.isfinite(result['unact']).all()))
            self.assertTrue(bool((result['boxes'][..., 2:] > 0).all()))
            self.assertLessEqual(float(result['actual_delta_pixels'].abs().max()), 4.001)
            self.assertTrue(bool((result['delta_pixels'].abs() <= result['limit_pixels'] + 1e-6).all()))
            self.assertTrue(torch.equal(result['limit_pixels'][:, 1], torch.zeros(1, 4)))
            clamped_seen |= bool(result['clamped_mask'].any())
        self.assertTrue(clamped_seen)

    def test_only_new_head_has_geometry_gradient_and_contexts_cleanup(self):
        from tools.c_coarse_boundary_geometry import CoarseBoundaryGeometryContext, CoarseBoundaryGeometryHead
        other = copy.deepcopy(self.model)
        first_head = CoarseBoundaryGeometryHead(evidence_dim=4)
        second_head = CoarseBoundaryGeometryHead(evidence_dim=4)
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with CoarseBoundaryGeometryContext(self.model, first_head) as first, \
                    CoarseBoundaryGeometryContext(other, second_head) as second:
                with torch.no_grad():
                    self.model()
                    other()
                self.assertTrue(torch.equal(first.pool['boxes'], second.pool['boxes']))
                geometry = first_head(*first.inputs())
                F.l1_loss(geometry['boxes'], torch.zeros_like(geometry['boxes'])).backward()
                self.assertGreater(float(first_head.readout.weight.grad.norm()), 0.)
                for name, parameter in self.model.named_parameters():
                    if 'coarse_geometry_head' not in name:
                        self.assertIsNone(parameter.grad, name)
                raise RuntimeError('intentional')
        self.assertEqual(len(self.model.frontend._forward_hooks), 0)
        self.assertEqual(len(self.model.frontend._forward_pre_hooks), 0)
        self.assertEqual(len(self.model.bbox._forward_hooks), 0)
        self.assertEqual(len(self.model.frontend.boundary_encoder._forward_pre_hooks), 0)
        self.assertIsNone(first.pool)
        self.assertIsNone(second.pool)


if __name__ == '__main__':
    unittest.main()
