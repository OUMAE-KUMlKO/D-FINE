"""Separate low-dimensional attention keys from uncompressed feature values."""
import inspect
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd, DFINEBoundaryScore
from src.zoo.dfine.query_attention import BoundaryAttentionQueryHead
from tests.test_boundary_score_model import FeatureEncoder, tiny_decoder
from tests.test_query_content_spatial import spatial_case


class FeatureValueAttentionTest(unittest.TestCase):
    def make_head(self):
        self.assertIn('value_dim', inspect.signature(BoundaryAttentionQueryHead).parameters)
        return BoundaryAttentionQueryHead(hidden_dim=16, evidence_dim=8, value_dim=16)

    def make_frontend(self, detach=False):
        self.assertIn('content_attention_value_source', inspect.signature(BoundaryScoreFrontEnd).parameters)
        old, run, inputs = spatial_case()
        model = BoundaryScoreFrontEnd(
            hidden_dim=16, num_classes=4, pool_size=360, evidence_dim=8,
            use_query_content=True, content_attention=True,
            content_attention_value_source='feature', detach_content_evidence=detach,
        )
        model.load_state_dict({k: v for k, v in old.state_dict().items()
                               if not k.startswith('content_head.')}, strict=False)
        return model, run, inputs

    def test_value_source_changes_content_without_changing_attention_weights(self):
        torch.manual_seed(6)
        head = self.make_head()
        query = torch.randn(1, 3, 16)
        keys = torch.randn(1, 3, 4, 3, 3, 8)
        values = torch.randn(1, 3, 4, 3, 3, 16)
        valid = torch.ones(1, 3, 4, 3, 3, dtype=torch.bool)
        valid[:, 1, :2] = False
        valid[:, 2] = False
        output, weights = head(query, keys, valid, value_samples=values)
        changed, other_weights = head(query, keys, valid, value_samples=values.flip(-1))
        torch.testing.assert_close(weights, other_weights, rtol=0, atol=0)
        self.assertGreater((output - changed).abs().sum(), 0)
        torch.testing.assert_close(weights[:, :2, 1:].sum(-1), torch.full((1, 2), .01))
        projected = head.value_projection(F.layer_norm(values, (16,))).flatten(2, 4)
        expected = weights[..., :1] * query + (weights[..., 1:, None] * projected).sum(2)
        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(output[:, 2], query[:, 2], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, 'value_samples'):
            head(query, keys, valid)

    def test_invalid_values_are_masked_before_normalization_and_have_no_gradient(self):
        head = self.make_head()
        query = torch.randn(1, 2, 16)
        keys = torch.randn(1, 2, 4, 3, 3, 8)
        values = torch.randn(1, 2, 4, 3, 3, 16, requires_grad=True)
        valid = torch.ones(1, 2, 4, 3, 3, dtype=torch.bool)
        valid[:, 0, 1:] = False
        valid[:, 1] = False
        output, weights = head(query, keys, valid, value_samples=values)
        corrupted = values.detach().masked_fill(~valid[..., None], float('nan'))
        other, other_weights = head(query, keys, valid, value_samples=corrupted)
        torch.testing.assert_close(output, other, rtol=0, atol=0)
        torch.testing.assert_close(weights, other_weights, rtol=0, atol=0)
        output.square().mean().backward()
        self.assertEqual(values.grad.masked_select(~valid[..., None]).count_nonzero(), 0)
        self.assertGreater(values.grad[valid].abs().sum(), 0)

    def test_frontend_samples_only_selected_raw_features_at_the_same_coordinates(self):
        model, run, inputs = self.make_frontend()
        with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sample:
            output = run(model)
        self.assertEqual(sample.call_count, 2)
        first, second = sample.call_args_list
        pool = output['pool']
        selected = pool['selected_local']
        expected_grid = first.args[1].gather(1, selected[..., None, None].expand(-1, -1, 36, 2))
        torch.testing.assert_close(second.args[1], expected_grid, rtol=0, atol=0)
        self.assertIs(second.args[0], inputs[1])
        self.assertEqual(second.args[1].shape, (1, 300, 36, 2))
        self.assertEqual(second.kwargs, first.kwargs)
        raw = F.grid_sample(inputs[1], expected_grid, **second.kwargs)
        raw = raw.permute(0, 2, 3, 1).reshape(1, 300, 4, 3, 3, 16)
        raw = raw * pool['content_attention_valid'][..., None]
        torch.testing.assert_close(pool['content_attention_value_samples'], raw, rtol=0, atol=0)
        self.assertEqual(pool['content_attention_samples'].shape[-1], 8)
        expected, weights = model.content_head(
            pool['content_original'], pool['content_attention_samples'],
            pool['content_attention_valid'], value_samples=raw,
        )
        torch.testing.assert_close(output['content'], expected, rtol=0, atol=0)
        torch.testing.assert_close(pool['content_attention_weights'], weights, rtol=0, atol=0)

    def test_off_skips_extra_sampling_and_preserves_selection_boxes_and_original_query(self):
        model, run, _ = self.make_frontend()
        on = run(model)
        model.content_enabled = False
        with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sample:
            off = run(model)
        self.assertEqual(sample.call_count, 1)
        for key in ('enc_logits', 'enc_boxes', 'boxes_unact'):
            torch.testing.assert_close(on[key], off[key], rtol=0, atol=0)
        for key in ('ids', 'selected_local', 'selection_scores'):
            torch.testing.assert_close(on['pool'][key], off['pool'][key], rtol=0, atol=0)
        torch.testing.assert_close(off['content'], on['pool']['content_original'], rtol=0, atol=0)
        self.assertFalse(off['content'].requires_grad)
        self.assertFalse(on['boxes_unact'].requires_grad)
        self.assertIsNone(off['pool']['content_attention_value_samples'])

    def test_detach_applies_to_both_sample_paths_but_not_head_parameters(self):
        for detach in (False, True):
            model, run, inputs = self.make_frontend(detach)
            with torch.no_grad():
                model.content_head.key_projection.weight.normal_(std=.1)
            output = run(model)
            for name in ('content_attention_samples', 'content_attention_value_samples'):
                self.assertEqual(output['pool'][name].requires_grad, not detach)
                if not detach:
                    output['pool'][name].retain_grad()
            output['content'].square().mean().backward()
            if detach:
                self.assertIsNone(inputs[1].grad)
            else:
                for name in ('content_attention_samples', 'content_attention_value_samples'):
                    self.assertGreater(output['pool'][name].grad.abs().sum(), 0)
                self.assertGreater(inputs[1].grad.abs().sum(), 0)
            for value in (inputs[0], inputs[2], inputs[3]):
                self.assertIsNone(value.grad)
            self.assertGreater(model.content_head.value_projection.weight.grad.abs().sum(), 0)

    def test_real_localization_has_first_step_value_then_second_step_key_input_gradients(self):
        self.assertIn('content_attention_value_source', inspect.signature(DFINEBoundaryScore).parameters)
        torch.manual_seed(27)
        model = DFINEBoundaryScore(
            nn.Identity(), FeatureEncoder(), tiny_decoder(), hidden_dim=8,
            query_pool_size=360, query_evidence_dim=8, checkpoint_strips=False,
            use_query_content=True, content_attention=True,
            content_attention_value_source='feature', detach_content_evidence=False,
        ).train()
        with torch.no_grad():
            model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in model.decoder.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
        captured = {}

        def capture(_module, _inputs, output):
            captured.update(output['pool'])
            captured['content_attention_samples'].retain_grad()
            captured['content_attention_value_samples'].retain_grad()

        handle = model.frontend.register_forward_hook(capture)
        optimizer = torch.optim.SGD(model.frontend.content_head.parameters(), lr=.1)
        features = torch.randn(1, 16, 20, 20, requires_grad=True)
        targets = [{'labels': torch.tensor([1]), 'boxes': torch.tensor([[.5, .5, .2, .2]])}]
        try:
            for step in range(2):
                model.zero_grad(set_to_none=True)
                output = model(features, targets)
                F.l1_loss(output['pred_boxes'], torch.full_like(output['pred_boxes'], .3)).backward()
                for projection in ('key_projection', 'value_projection'):
                    gradient = getattr(model.frontend.content_head, projection).weight.grad
                    self.assertTrue(torch.isfinite(gradient).all())
                    self.assertGreater(gradient.abs().sum(), 0)
                value_grad = captured['content_attention_value_samples'].grad
                key_grad = captured['content_attention_samples'].grad
                self.assertTrue(torch.isfinite(value_grad).all())
                self.assertGreater(value_grad.abs().sum(), 0)
                self.assertTrue(torch.isfinite(key_grad).all())
                self.assertEqual(bool(key_grad.count_nonzero()), step > 0)
                query_grad = model.frontend.content_head.query_projection.weight.grad
                self.assertEqual(bool(query_grad.count_nonzero()), step > 0)
                optimizer.step()
        finally:
            handle.remove()

    def test_default_state_compatibility_and_only_value_projection_changes_shape(self):
        for cls in (BoundaryScoreFrontEnd, DFINEBoundaryScore):
            self.assertIn('content_attention_value_source', inspect.signature(cls).parameters)
            self.assertEqual(inspect.signature(cls).parameters['content_attention_value_source'].default,
                             'evidence')
        torch.manual_seed(11)
        default = BoundaryAttentionQueryHead()
        torch.manual_seed(11)
        explicit = BoundaryAttentionQueryHead(value_dim=32)
        for key, value in default.state_dict().items():
            torch.testing.assert_close(value, explicit.state_dict()[key], rtol=0, atol=0)
        torch.manual_seed(11)
        feature = BoundaryAttentionQueryHead(value_dim=256)
        self.assertEqual(default.state_dict().keys(), feature.state_dict().keys())
        for key, value in default.state_dict().items():
            if key != 'value_projection.weight':
                torch.testing.assert_close(value, feature.state_dict()[key], rtol=0, atol=0)
        count = lambda model: sum(p.numel() for p in model.parameters())
        self.assertEqual(count(feature) - count(default), 57344)
        for kwargs in ({'content_attention_value_source': 'unknown'},
                       {'content_attention_value_source': 'feature'},
                       {'content_attention_value_source': 'feature', 'use_query_content': True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                BoundaryScoreFrontEnd(**kwargs)


if __name__ == '__main__':
    unittest.main()
