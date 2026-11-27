"""Selected C evidence changes only the first stride-8 sampling coordinates."""
import importlib
import inspect
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd, DFINEBoundaryScore
from src.zoo.dfine.dfine_decoder import DFINETransformer, MSDeformableAttention


class Pyramid(nn.Module):
    hidden_dim = 16

    def forward(self, images):
        return [F.avg_pool2d(images, stride) for stride in (8, 16, 32)]


class BoundaryFirstSamplingTest(unittest.TestCase):
    def make_model(self, enabled=True):
        self.assertIn('first_sampling', inspect.signature(DFINEBoundaryScore).parameters)
        torch.manual_seed(32)
        decoder = DFINETransformer(
            num_classes=4, hidden_dim=16, num_queries=300, feat_channels=[16] * 3,
            feat_strides=[8, 16, 32], num_levels=3, num_layers=6, nhead=8,
            num_points=[3, 6, 3], dim_feedforward=32, num_denoising=4,
        )
        model = DFINEBoundaryScore(
            nn.Identity(), Pyramid(), decoder, hidden_dim=8, query_pool_size=360,
            query_evidence_dim=32, checkpoint_strips=False, first_sampling=enabled,
        )
        # Trained C regression heads are nonzero; randomize tiny fixture likewise.
        with torch.no_grad():
            model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in model.decoder.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
        return model

    def test_head_is_zero_initialized_bounded_and_has_only_18432_parameters(self):
        name = 'src.zoo.dfine.boundary_sampling'
        self.assertIsNotNone(importlib.util.find_spec(name))
        head = importlib.import_module(name).BoundaryFirstSamplingHead()
        evidence = torch.randn(2, 7, 4, 3, 32)
        output = head(evidence)
        self.assertEqual(output.shape, (2, 7, 8, 3, 2))
        self.assertEqual(output.count_nonzero(), 0)
        self.assertEqual(sum(p.numel() for p in head.parameters()), 18432)
        self.assertEqual(set(head.state_dict()), {'projection.weight'})
        with torch.no_grad():
            head.projection.weight.normal_(std=10)
        self.assertLessEqual(head(evidence).abs().max(), 2)

    def test_frontend_reuses_one_sample_and_exports_selected_order_without_detach(self):
        self.assertIn('export_boundary_evidence', inspect.signature(BoundaryScoreFrontEnd).parameters)
        torch.manual_seed(2)
        frontend = BoundaryScoreFrontEnd(
            hidden_dim=16, num_classes=4, pool_size=360, export_boundary_evidence=True,
        )
        feature = torch.randn(1, 16, 20, 20, requires_grad=True)
        memory = torch.randn(1, 400, 16, requires_grad=True)
        bbox_head, score_head = nn.Linear(16, 4), nn.Linear(16, 4)
        with patch.object(frontend, '_structured_boundary_evidence',
                          wraps=frontend._structured_boundary_evidence) as evidence_call:
            with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sample:
                output = frontend(memory, score_head(memory), torch.randn(1, 400, 4), feature,
                                  bbox_head, score_head, [[20, 20]])
        self.assertEqual(sample.call_count, 1)
        self.assertEqual(evidence_call.call_count, 1)
        evidence = output['pool']['selected_boundary_evidence']
        self.assertEqual(evidence.shape, (1, 300, 4, 3, 32))
        self.assertTrue(evidence.requires_grad)
        self.assertFalse(output['content'].requires_grad)
        self.assertFalse(output['boxes_unact'].requires_grad)
        expected = frontend._structured_boundary_evidence(
            feature, output['enc_boxes'].detach(), (160, 160), pool_memory=output['pool']['memory'])
        selected = output['pool']['selected_local']
        expected = expected.flatten(2).gather(1, selected[..., None].expand(-1, -1, 384))
        torch.testing.assert_close(evidence.flatten(2), expected, rtol=0, atol=0)

    def test_attention_only_changes_first_level_and_preserves_native_weights(self):
        self.assertIn('first_sampling_offsets', inspect.signature(MSDeformableAttention.forward).parameters)
        attention = MSDeformableAttention(16, 8, 3, [3, 6, 3])
        query, refs = torch.randn(1, 5, 16), torch.rand(1, 5, 1, 4)
        values = tuple(torch.randn(1, 8, 2, h * w) for h, w in ((8, 8), (4, 4), (2, 2)))
        records = []
        observer = lambda event, payload: records.append(payload)
        native = attention(query, refs, values, [[8, 8], [4, 4], [2, 2]],
                           first_sampling_observer=observer)
        zeros = torch.zeros(1, 5, 8, 3, 2)
        identical = attention(query, refs, values, [[8, 8], [4, 4], [2, 2]],
                              first_sampling_offsets=zeros)
        torch.testing.assert_close(native, identical, rtol=0, atol=0)
        offsets = torch.full_like(zeros, .001)
        changed = attention(query, refs, values, [[8, 8], [4, 4], [2, 2]],
                            first_sampling_offsets=offsets, first_sampling_observer=observer)
        torch.testing.assert_close(records[0]['attention_weights'], records[1]['attention_weights'], rtol=0, atol=0)
        torch.testing.assert_close(records[0]['locations'][..., 3:, :], records[1]['locations'][..., 3:, :], rtol=0, atol=0)
        torch.testing.assert_close(records[1]['locations'][..., :3, :],
                                   records[0]['locations'][..., :3, :] + offsets, rtol=0, atol=0)
        self.assertGreater((native - changed).abs().sum(), 0)

    def test_full_model_zero_identity_then_only_first_attention_moves(self):
        model = self.make_model().eval()
        original = self.make_model(enabled=False).eval()
        loaded = model.load_state_dict(original.state_dict(), strict=False)
        self.assertEqual(loaded.missing_keys, ['first_sampling_head.projection.weight'])
        self.assertEqual(loaded.unexpected_keys, [])
        images = torch.randn(1, 16, 160, 192)
        records = []
        model.first_sampling_observer = lambda event, payload: records.append((event, payload))
        with torch.no_grad():
            original_output = original(images)
            on = model(images)
            initial = records.copy()
            records.clear()
            model.first_sampling_enabled = False
            off = model(images)
        for key in on:
            torch.testing.assert_close(on[key], off[key], rtol=0, atol=0)
            torch.testing.assert_close(on[key], original_output[key], rtol=0, atol=0)
        self.assertEqual(sum(event == 'first_attention' for event, _ in initial), 1)
        self.assertEqual([p['layer_index'] for e, p in initial if e == 'layer_boxes'], list(range(6)))
        initial_input = next(p for e, p in initial if e == 'sampling_input')
        off_input = next(p for e, p in records if e == 'sampling_input')
        for key in ('content', 'boxes_unact', 'selected_indices'):
            torch.testing.assert_close(initial_input[key], off_input[key], rtol=0, atol=0)
        per_layer_offsets = []
        hooks = [layer.cross_attn.register_forward_pre_hook(
            lambda _module, _args, kwargs: per_layer_offsets.append(kwargs['first_sampling_offsets']),
            with_kwargs=True,
        ) for layer in model.decoder.decoder.layers]
        with torch.no_grad():
            model.first_sampling_head.projection.weight.normal_(std=.01)
            model.first_sampling_enabled = True
            records.clear()
            changed = model(images)
        for hook in hooks:
            hook.remove()
        self.assertIsNotNone(per_layer_offsets[0])
        self.assertEqual(per_layer_offsets[1:], [None] * 5)
        inputs = next(p for e, p in records if e == 'sampling_input')
        attn = next(p for e, p in records if e == 'first_attention')
        expected = inputs['delta_pixels'] / torch.tensor([192, 160])
        torch.testing.assert_close(attn['locations'][..., :3, :],
                                   attn['original_locations'][..., :3, :] + expected)
        torch.testing.assert_close(attn['locations'][..., 3:, :],
                                   attn['original_locations'][..., 3:, :], rtol=0, atol=0)
        self.assertGreater((changed['pred_boxes'] - off['pred_boxes']).abs().sum(), 0)

    def test_dn_prefix_unchanged_and_localization_trains_weight_then_evidence(self):
        model = self.make_model().train()
        images = torch.randn(1, 16, 160, 192)
        targets = [{'labels': torch.tensor([0, 1]),
                    'boxes': torch.tensor([[.3, .4, .1, .15], [.6, .7, .08, .1]])}]
        optimizer = torch.optim.SGD(model.first_sampling_head.parameters(), lr=.1)
        for step in range(2):
            records = {}
            def observe(event, payload):
                if event in ('sampling_input', 'first_attention'):
                    records[event] = payload
            model.first_sampling_observer = observe
            optimizer.zero_grad(set_to_none=True)
            output = model(images, targets)
            evidence = records['sampling_input']['evidence']
            weight = model.first_sampling_head.projection.weight
            loss = F.l1_loss(output['pre_outputs']['pred_boxes'],
                             torch.full_like(output['pre_outputs']['pred_boxes'], .4))
            gradients = torch.autograd.grad(loss, (weight, evidence), retain_graph=True)
            self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
            self.assertGreater(gradients[0].abs().sum(), 0)
            self.assertGreater(gradients[1].abs().sum(), 0) if step else self.assertEqual(gradients[1].count_nonzero(), 0)
            attention = records['first_attention']
            n = output['dn_meta']['dn_num_split'][0]
            self.assertEqual(attention['num_denoising'], n)
            self.assertGreater(n, 0)
            torch.testing.assert_close(attention['locations'][:, :n], attention['original_locations'][:, :n], rtol=0, atol=0)
            loss.backward()
            optimizer.step()


if __name__ == '__main__':
    unittest.main()
