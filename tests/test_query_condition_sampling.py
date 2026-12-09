"""Query gates reuse selected C evidence and preserve the trained first head."""
import inspect
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_sampling import BoundaryFirstSamplingHead
from src.zoo.dfine.boundary_score import DFINEBoundaryScore
from src.zoo.dfine.dfine_decoder import DFINETransformer
from tests.test_boundary_first_sampling import Pyramid


class QueryConditionSamplingTest(unittest.TestCase):
    def make_head(self):
        self.assertIn('query_conditioned', inspect.signature(BoundaryFirstSamplingHead).parameters)
        head = BoundaryFirstSamplingHead(query_conditioned=True)
        with torch.no_grad():
            head.projection.weight.normal_(std=.02)
        return head

    def make_model(self, conditioned=True):
        self.assertIn('first_sampling_query_conditioned', inspect.signature(DFINEBoundaryScore).parameters)
        torch.manual_seed(32)
        decoder = DFINETransformer(
            num_classes=4, hidden_dim=16, num_queries=300, feat_channels=[16] * 3,
            feat_strides=[8, 16, 32], num_levels=3, num_layers=6, nhead=8,
            num_points=[3, 6, 3], dim_feedforward=32, num_denoising=4,
        )
        model = DFINEBoundaryScore(
            nn.Identity(), Pyramid(), decoder, hidden_dim=8, query_pool_size=360,
            query_evidence_dim=32, checkpoint_strips=False, first_sampling=True,
            first_sampling_query_conditioned=conditioned,
        )
        with torch.no_grad():
            model.first_sampling_head.projection.weight.normal_(std=.02)
            model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in model.decoder.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
        return model

    def test_zero_gate_matches_trained_head_and_adds_only_8192_parameters(self):
        head = self.make_head()
        original = BoundaryFirstSamplingHead()
        original.projection.weight.data.copy_(head.projection.weight)
        self.assertEqual(set(head.state_dict()) - set(original.state_dict()), {'query_projection.weight'})
        self.assertEqual(head.query_projection.weight.shape, (32, 256))
        self.assertEqual(sum(p.numel() for p in head.parameters()) -
                         sum(p.numel() for p in original.parameters()), 8192)
        self.assertIsNone(head.query_projection.bias)
        self.assertFalse(head.query_norm.elementwise_affine)
        self.assertEqual(head.query_projection.weight.count_nonzero(), 0)
        evidence, query = torch.randn(2, 7, 4, 3, 32), torch.randn(2, 7, 256)
        observed = []
        head.condition_observer = observed.append
        torch.testing.assert_close(head(evidence, query), original(evidence), rtol=0, atol=0)
        torch.testing.assert_close(observed[-1]['gate'], torch.ones(2, 7, 32), rtol=0, atol=0)
        torch.testing.assert_close(observed[-1]['permutation'], torch.arange(7), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, 'query'):
            head(evidence)
        head.condition_mode = 'off'
        torch.testing.assert_close(head(evidence), original(evidence), rtol=0, atol=0)

    def test_gate_follows_normalize_then_modulate_formula_and_detaches_query(self):
        head = self.make_head()
        with torch.no_grad():
            head.query_projection.weight.normal_(std=.03)
        evidence = torch.randn(2, 7, 4, 3, 32, requires_grad=True)
        query = torch.randn(2, 7, 256, requires_grad=True)
        records = []
        head.condition_observer = records.append
        output = head(evidence, query)
        gate = 1 + head.query_projection(head.query_norm(query.detach())).tanh()
        z = head.norm(evidence.flatten(2)).reshape_as(evidence)
        expected = 2 * head.projection((z * gate[:, :, None, None, :]).flatten(2)).tanh()
        torch.testing.assert_close(output.flatten(2), expected, rtol=0, atol=0)
        torch.testing.assert_close(records[-1]['gate'], gate, rtol=0, atol=0)
        self.assertFalse(records[-1]['original_query'].requires_grad)
        self.assertFalse(records[-1]['condition_query'].requires_grad)
        gradients = torch.autograd.grad(output.square().mean(),
            (head.query_projection.weight, evidence, query), allow_unused=True)
        for gradient in gradients[:2]:
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum(), 0)
        self.assertIsNone(gradients[2])
        self.assertLessEqual(output.abs().max(), 2.)

    def test_shuffle_is_local_deterministic_derangement_without_rng_changes(self):
        head = self.make_head()
        with torch.no_grad():
            head.query_projection.weight.normal_(std=.03)
        evidence, query = torch.randn(2, 7, 4, 3, 32), torch.randn(2, 7, 256)
        evidence_before, query_before = evidence.clone(), query.clone()
        records = []
        head.condition_observer = records.append
        head.condition_mode = 'shuffle'
        rng = torch.get_rng_state().clone()
        first = head(evidence, query)
        second = head(evidence, query)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        permutation = records[-1]['permutation']
        self.assertTrue((permutation != torch.arange(7)).all())
        torch.testing.assert_close(permutation.sort().values, torch.arange(7), rtol=0, atol=0)
        torch.testing.assert_close(records[-1]['condition_query'], query[:, permutation], rtol=0, atol=0)
        torch.testing.assert_close(records[-1]['original_query'], query, rtol=0, atol=0)
        torch.testing.assert_close(evidence, evidence_before, rtol=0, atol=0)
        torch.testing.assert_close(query, query_before, rtol=0, atol=0)
        head.condition_mode = 'normal'
        torch.testing.assert_close(first, head(evidence, query[:, permutation]), rtol=0, atol=0)
        head.condition_mode = 'shuffle'
        self.assertTrue(torch.isfinite(head(evidence[:, :1], query[:, :1])).all())

    def test_zero_gate_matches_complete_trained_model_at_all_six_layers(self):
        original, model = self.make_model(False).eval(), self.make_model().eval()
        loaded = model.load_state_dict(original.state_dict(), strict=False)
        self.assertEqual(loaded.missing_keys, ['first_sampling_head.query_projection.weight'])
        self.assertFalse(loaded.unexpected_keys)
        self.assertEqual(model.first_sampling_head.query_projection.in_features, model.decoder.hidden_dim)
        images = torch.randn(1, 16, 160, 192)
        old_records, new_records = [], []
        original.first_sampling_observer = lambda event, data: old_records.append((event, data))
        model.first_sampling_observer = lambda event, data: new_records.append((event, data))
        with torch.no_grad():
            old, new = original(images), model(images)
        for key in old:
            torch.testing.assert_close(old[key], new[key], rtol=0, atol=0)
        self.assertEqual([p['layer_index'] for e, p in new_records if e == 'layer_boxes'], list(range(6)))
        for (old_event, old_data), (new_event, new_data) in zip(old_records, new_records):
            self.assertEqual(old_event, new_event)
            for key in old_data:
                if torch.is_tensor(old_data[key]):
                    torch.testing.assert_close(old_data[key], new_data[key], rtol=0, atol=0)

    def test_nonzero_modes_preserve_frontend_and_only_move_first_stride8_sampling(self):
        model = self.make_model().eval()
        with torch.no_grad():
            model.first_sampling_head.query_projection.weight.normal_(std=.08)
        images = torch.randn(1, 16, 160, 192)
        records, conditions, offsets = [], [], []
        model.first_sampling_observer = lambda event, data: records.append((event, data))
        model.first_sampling_head.condition_observer = conditions.append
        hooks = [layer.cross_attn.register_forward_pre_hook(
            lambda module, args, kwargs: offsets.append(kwargs['first_sampling_offsets']), with_kwargs=True,
        ) for layer in model.decoder.decoder.layers]
        runs = {}
        try:
            with torch.no_grad(), patch.object(model.frontend, '_structured_boundary_evidence',
                    wraps=model.frontend._structured_boundary_evidence) as sample:
                for mode in ('off', 'normal', 'shuffle'):
                    records.clear()
                    model.first_sampling_head.condition_mode = mode
                    runs[mode] = (model(images), records.copy())
                self.assertEqual(sample.call_count, 3)
        finally:
            for hook in hooks:
                hook.remove()
        baseline = next(p for e, p in runs['off'][1] if e == 'sampling_input')
        original_attention = next(p for e, p in runs['off'][1] if e == 'first_attention')
        for index, mode in enumerate(('off', 'normal', 'shuffle')):
            _, current = runs[mode]
            inputs = next(p for e, p in current if e == 'sampling_input')
            attention = next(p for e, p in current if e == 'first_attention')
            self.assertEqual(conditions[index]['mode'], mode)
            torch.testing.assert_close(conditions[index]['original_query'], inputs['content'], rtol=0, atol=0)
            for key in ('evidence', 'content', 'boxes_unact', 'selected_indices'):
                torch.testing.assert_close(inputs[key], baseline[key], rtol=0, atol=0)
            for key in ('original_locations', 'attention_weights'):
                torch.testing.assert_close(attention[key], original_attention[key], rtol=0, atol=0)
            torch.testing.assert_close(attention['locations'][..., 3:, :],
                attention['original_locations'][..., 3:, :], rtol=0, atol=0)
            torch.testing.assert_close(attention['locations'][..., :3, :],
                attention['original_locations'][..., :3, :] + inputs['delta_pixels']/torch.tensor([192, 160]),
                rtol=0, atol=0)
            self.assertLessEqual(inputs['delta_pixels'].abs().max(), 2.)
            self.assertIsNotNone(offsets[index * 6])
            self.assertEqual(offsets[index * 6 + 1:index * 6 + 6], [None] * 5)
        torch.testing.assert_close(conditions[0]['gate'], torch.ones(1, 300, 32), rtol=0, atol=0)
        self.assertGreater(baseline['delta_pixels'].abs().sum(), 0)
        self.assertGreater((runs['normal'][0]['pred_boxes'] - runs['off'][0]['pred_boxes']).abs().sum(), 0)
        self.assertGreater((runs['shuffle'][0]['pred_boxes'] - runs['normal'][0]['pred_boxes']).abs().sum(), 0)

    def test_frozen_old_parameters_allow_pre_first_and_final_gradients_with_dn_unchanged(self):
        model = self.make_model().train()
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name == 'first_sampling_head.query_projection.weight')
        images = torch.randn(1, 16, 160, 192)
        targets = [{'labels': torch.tensor([0, 1]),
                    'boxes': torch.tensor([[.3, .4, .1, .15], [.6, .7, .08, .1]])}]
        records = []
        model.first_sampling_observer = lambda event, data: records.append((event, data))
        output = model(images, targets)
        pre = next(p['boxes'] for e, p in records if e == 'pre_boxes')
        first = next(p['boxes'] for e, p in records if e == 'layer_boxes' and p['layer_index'] == 0)
        for boxes in (pre, first, output['pred_boxes']):
            loss = F.l1_loss(boxes, torch.full_like(boxes, .4))
            gradient, = torch.autograd.grad(loss, model.first_sampling_head.query_projection.weight,
                                             retain_graph=True)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum(), 0)
        attention = next(p for e, p in records if e == 'first_attention')
        n = output['dn_meta']['dn_num_split'][0]
        self.assertGreater(n, 0)
        self.assertEqual(attention['num_denoising'], n)
        torch.testing.assert_close(attention['locations'][:, :n], attention['original_locations'][:, :n],
                                   rtol=0, atol=0)
        torch.testing.assert_close(attention['locations'][..., 3:, :],
                                   attention['original_locations'][..., 3:, :], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
