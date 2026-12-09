"""A zero-start second-layer head reuses C evidence and leaves the first layer intact."""
import inspect
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import DFINEBoundaryScore
from src.zoo.dfine.dfine_decoder import DFINETransformer
from tests.test_boundary_first_sampling import Pyramid


class SecondBoundarySamplingTest(unittest.TestCase):
    def make_model(self, second=True, first=True):
        self.assertIn('second_sampling', inspect.signature(DFINEBoundaryScore).parameters)
        torch.manual_seed(32)
        decoder = DFINETransformer(
            num_classes=4, hidden_dim=16, num_queries=300, feat_channels=[16] * 3,
            feat_strides=[8, 16, 32], num_levels=3, num_layers=6, nhead=8,
            num_points=[3, 6, 3], dim_feedforward=32, num_denoising=4,
        )
        model = DFINEBoundaryScore(
            nn.Identity(), Pyramid(), decoder, hidden_dim=8, query_pool_size=360,
            query_evidence_dim=32, checkpoint_strips=False, first_sampling=first,
            second_sampling=second,
        )
        with torch.no_grad():
            model.first_sampling_head.projection.weight.normal_(std=.01)
            model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in model.decoder.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
        return model

    def test_optional_second_head_has_only_zero_projection_and_requires_first(self):
        original = self.make_model(second=False)
        self.assertIsNone(original.second_sampling_head)
        self.assertFalse(original.second_sampling_enabled)
        model = self.make_model()
        new = {key for key in model.state_dict() if key not in original.state_dict()}
        self.assertEqual(new, {'second_sampling_head.projection.weight'})
        self.assertEqual(model.second_sampling_head.projection.weight.numel(), 18432)
        self.assertEqual(model.second_sampling_head.projection.weight.count_nonzero(), 0)
        self.assertEqual(inspect.signature(DFINEBoundaryScore).parameters['second_sampling'].default, False)
        with self.assertRaisesRegex(ValueError, 'first'):
            self.make_model(first=False)

    def test_zero_head_matches_original_and_onoff_without_extra_c_sampling(self):
        original = self.make_model(second=False).eval()
        model = self.make_model().eval()
        loaded = model.load_state_dict(original.state_dict(), strict=False)
        self.assertEqual(loaded.missing_keys, ['second_sampling_head.projection.weight'])
        self.assertFalse(loaded.unexpected_keys)
        images = torch.randn(1, 16, 160, 192)
        first, second = [], []
        model.first_sampling_observer = lambda event, data: first.append((event, data))
        model.second_sampling_observer = lambda event, data: second.append((event, data))
        with torch.no_grad(), patch.object(model.frontend, '_structured_boundary_evidence',
                                           wraps=model.frontend._structured_boundary_evidence) as sample:
            on = model(images)
            self.assertEqual(sample.call_count, 1)
            evidence1 = next(p['evidence'] for e, p in first if e == 'sampling_input')
            evidence2 = next(p['evidence'] for e, p in second if e == 'sampling_input')
            self.assertIs(evidence1, evidence2)
            self.assertEqual([p['layer_index'] for e, p in second if e == 'layer_boxes'], list(range(6)))
            self.assertEqual(sum(e == 'second_attention' for e, p in second), 1)
            self.assertEqual(sum(e == 'first_attention' for e, p in first), 1)
            model.second_sampling_enabled = False
            off = model(images)
            old = original(images)
        for key in on:
            torch.testing.assert_close(on[key], off[key], rtol=0, atol=0)
            torch.testing.assert_close(on[key], old[key], rtol=0, atol=0)

    def test_nonzero_head_changes_only_second_stride8_offsets_and_not_initial_state(self):
        model = self.make_model().eval()
        images = torch.randn(1, 16, 160, 192)
        records = []
        model.second_sampling_observer = lambda event, data: records.append((event, data))
        with torch.no_grad():
            model.second_sampling_enabled = False
            off = model(images)
            before = records.copy()
            records.clear()
            model.second_sampling_head.projection.weight.normal_(std=.01)
            model.second_sampling_enabled = True
            on = model(images)
        a = next(p for e, p in before if e == 'sampling_input')
        b = next(p for e, p in records if e == 'sampling_input')
        for key in ('content', 'boxes_unact', 'selected_indices', 'evidence'):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        for event in ('pre_boxes',):
            torch.testing.assert_close(next(p['boxes'] for e,p in before if e == event),
                                       next(p['boxes'] for e,p in records if e == event), rtol=0, atol=0)
        torch.testing.assert_close(next(p['boxes'] for e,p in before if e == 'layer_boxes' and p['layer_index'] == 0),
                                   next(p['boxes'] for e,p in records if e == 'layer_boxes' and p['layer_index'] == 0), rtol=0, atol=0)
        attn = next(p for e,p in records if e == 'second_attention')
        self.assertLessEqual(b['delta_pixels'].abs().max(), 2.)
        torch.testing.assert_close(attn['locations'][..., :3, :],
            attn['original_locations'][..., :3, :] + b['delta_pixels']/torch.tensor([192,160]), rtol=0, atol=0)
        torch.testing.assert_close(attn['locations'][..., 3:, :], attn['original_locations'][..., 3:, :], rtol=0, atol=0)
        self.assertGreater((on['pred_boxes'] - off['pred_boxes']).abs().sum(), 0)
        offsets = []
        hooks = [layer.cross_attn.register_forward_pre_hook(
            lambda module, args, kwargs: offsets.append(kwargs['first_sampling_offsets']), with_kwargs=True,
        ) for layer in model.decoder.decoder.layers]
        with torch.no_grad():
            model(images)
        for handle in hooks:
            handle.remove()
        self.assertIsNotNone(offsets[0])
        self.assertIsNotNone(offsets[1])
        self.assertEqual(offsets[2:], [None]*4)

    def test_frozen_original_parameters_keep_later_localization_gradient_and_dn_padding(self):
        model = self.make_model().train()
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith('second_sampling_head.'))
        images = torch.randn(1, 16, 160, 192)
        targets = [{'labels': torch.tensor([0,1]),
                    'boxes': torch.tensor([[.3,.4,.1,.15],[.6,.7,.08,.1]])}]
        records = []
        model.second_sampling_observer = lambda event, data: records.append((event, data))
        output = model(images, targets)
        weight = model.second_sampling_head.projection.weight
        pre = next(p['boxes'] for e,p in records if e == 'pre_boxes')
        first = next(p['boxes'] for e,p in records if e == 'layer_boxes' and p['layer_index'] == 0)
        second = next(p['boxes'] for e,p in records if e == 'layer_boxes' and p['layer_index'] == 1)
        self.assertFalse(pre.requires_grad)
        self.assertFalse(first.requires_grad)
        for boxes in (second, output['pred_boxes']):
            loss = F.l1_loss(boxes, torch.full_like(boxes, .4))
            gradient, = torch.autograd.grad(loss, weight, retain_graph=True)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum(), 0)
        attn = next(p for e,p in records if e == 'second_attention')
        n = output['dn_meta']['dn_num_split'][0]
        self.assertEqual(attn['num_denoising'], n)
        self.assertGreater(n, 0)
        torch.testing.assert_close(attn['locations'][:, :n], attn['original_locations'][:, :n], rtol=0, atol=0)
        torch.testing.assert_close(attn['locations'][..., 3:, :], attn['original_locations'][..., 3:, :], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
