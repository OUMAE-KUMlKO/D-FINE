"""Boundary QKV reconstruction preserves C selection and opens evidence gradients."""
import importlib.util
import inspect
import math
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd, DFINEBoundaryScore
from tests.test_boundary_score_model import FeatureEncoder, tiny_decoder
from tests.test_query_content_spatial import spatial_case


class QueryAttentionTest(unittest.TestCase):
    def make_head(self):
        self.assertIsNotNone(importlib.util.find_spec('src.zoo.dfine.query_attention'),
                             'Boundary attention reconstruction module is required')
        from src.zoo.dfine.query_attention import BoundaryAttentionQueryHead
        return BoundaryAttentionQueryHead(hidden_dim=16, evidence_dim=8)

    def make_frontend(self, detach=False):
        self.assertIn('content_attention', inspect.signature(BoundaryScoreFrontEnd).parameters)
        old, run, inputs = spatial_case()
        model = BoundaryScoreFrontEnd(
            hidden_dim=16, num_classes=4, pool_size=360, evidence_dim=8,
            use_query_content=True, content_attention=True, detach_content_evidence=detach,
        )
        base = {key: value for key, value in old.state_dict().items()
                if not key.startswith('content_head.')}
        loaded = model.load_state_dict(base, strict=False)
        self.assertFalse(loaded.unexpected_keys)
        self.assertTrue(all(key.startswith('content_head.') for key in loaded.missing_keys))
        return model, run, inputs

    def test_initial_boundary_mass_is_one_percent_for_any_valid_count(self):
        torch.manual_seed(21)
        head = self.make_head()
        query = torch.randn(2, 4, 16)
        samples = torch.randn(2, 4, 4, 3, 3, 8)
        valid = torch.ones(2, 4, 4, 3, 3, dtype=torch.bool)
        valid[:, 1, :2] = False
        valid[:, 2] = False
        valid[:, 2, 0, 0, 0] = True
        valid[:, 3] = False
        output, weights = head(query, samples, valid)
        self.assertEqual(tuple(weights.shape), (2, 4, 37))
        self.assertEqual(weights.dtype, torch.float32)
        torch.testing.assert_close(weights[:, :3, 1:].sum(-1), torch.full((2, 3), .01))
        torch.testing.assert_close(weights[:, :3, 0], torch.full((2, 3), .99))
        self.assertEqual(weights[..., 1:].masked_select(~valid.flatten(2)).count_nonzero(), 0)
        torch.testing.assert_close(output[:, 3], query[:, 3], rtol=0, atol=0)
        values = head.value_projection(F.layer_norm(samples, (8,))).flatten(2, 4)
        mean = (values * valid.flatten(2)[..., None]).sum(2) / valid.flatten(2).sum(2).clamp_min(1)[..., None]
        torch.testing.assert_close(output[:, :3], .99 * query[:, :3] + .01 * mean[:, :3])
        self.assertGreater(head.query_projection.weight.count_nonzero(), 0)
        self.assertGreater(head.value_projection.weight.count_nonzero(), 0)
        for value in (head.key_projection.weight, head.side_position,
                      head.along_position, head.normal_position):
            self.assertEqual(value.count_nonzero(), 0)
        self.assertAlmostEqual(head.semantic_bias.item(), math.log(99), places=6)
        self.assertFalse(any(isinstance(module, nn.LayerNorm) for module in head.modules()))

    def test_learned_formula_uses_ordered_keys_and_has_no_output_residual(self):
        torch.manual_seed(13)
        head = self.make_head()
        with torch.no_grad():
            head.key_projection.weight.normal_(std=.2)
            head.side_position.normal_(std=.2)
            head.along_position.normal_(std=.2)
            head.normal_position.normal_(std=.2)
            head.semantic_bias.fill_(.3)
        query = torch.randn(1, 2, 16)
        samples = torch.randn(1, 2, 4, 3, 3, 8)
        valid = torch.ones(1, 2, 4, 3, 3, dtype=torch.bool)
        valid[:, 1, :2] = False
        output, weights = head(query, samples, valid)
        normalized = F.layer_norm(samples, (8,))
        keys = (head.key_projection(normalized)
                + head.side_position[:, None, None, :]
                + head.along_position[None, :, None, :]
                + head.normal_position[None, None, :, :]).flatten(2, 4)
        projected_query = head.query_projection(F.layer_norm(query, (16,)))
        boundary_logits = (projected_query[:, :, None] * keys).sum(-1) / math.sqrt(keys.shape[-1])
        boundary_logits = boundary_logits.masked_fill(~valid.flatten(2), -torch.inf)
        semantic_logits = valid.flatten(2).sum(-1).float().log() + head.semantic_bias
        expected_weights = torch.cat((semantic_logits[..., None], boundary_logits), -1).softmax(-1)
        values = head.value_projection(normalized).flatten(2, 4)
        expected = expected_weights[..., :1] * query + (expected_weights[..., 1:, None] * values).sum(2)
        torch.testing.assert_close(weights, expected_weights)
        torch.testing.assert_close(output, expected)
        self.assertGreater((output - query).abs().sum(), 0)

    def test_masked_samples_do_not_change_output_or_receive_gradients(self):
        head = self.make_head()
        query = torch.randn(1, 2, 16)
        samples = torch.randn(1, 2, 4, 3, 3, 8, requires_grad=True)
        valid = torch.ones(1, 2, 4, 3, 3, dtype=torch.bool)
        valid[:, 0, :2] = False
        valid[:, 1] = False
        output, weights = head(query, samples, valid)
        changed = samples.detach().masked_fill(~valid[..., None], float('nan'))
        other, other_weights = head(query, changed, valid)
        torch.testing.assert_close(output, other, rtol=0, atol=0)
        torch.testing.assert_close(weights, other_weights, rtol=0, atol=0)
        output.square().mean().backward()
        self.assertEqual(samples.grad.masked_select(~valid[..., None].expand_as(samples)).count_nonzero(), 0)
        self.assertGreater(samples.grad[valid].abs().sum(), 0)

    def test_key_value_and_evidence_learn_first_then_query_learns_second(self):
        torch.manual_seed(19)
        head = self.make_head()
        optimizer = torch.optim.SGD(head.parameters(), lr=.1)
        query = torch.randn(1, 3, 16)
        samples = torch.randn(1, 3, 4, 3, 3, 8, requires_grad=True)
        valid = torch.ones(1, 3, 4, 3, 3, dtype=torch.bool)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            samples.grad = None
            output, _ = head(query, samples, valid)
            F.mse_loss(output, torch.full_like(output, .3)).backward()
            for value in (head.key_projection.weight, head.value_projection.weight,
                          head.side_position, head.along_position, head.normal_position,
                          head.semantic_bias, samples):
                self.assertTrue(torch.isfinite(value.grad).all())
                self.assertGreater(value.grad.abs().sum(), 0)
            query_gradient = head.query_projection.weight.grad
            self.assertTrue(torch.isfinite(query_gradient).all())
            self.assertEqual(bool(query_gradient.count_nonzero()), step > 0)
            optimizer.step()

    def test_autocast_preserves_fp32_softmax_and_original_output_dtype(self):
        head = self.make_head()
        query = torch.randn(1, 2, 16)
        samples = torch.randn(1, 2, 4, 3, 3, 8)
        valid = torch.ones(1, 2, 4, 3, 3, dtype=torch.bool)
        valid[:, 1] = False
        with torch.autocast('cpu', dtype=torch.bfloat16):
            output, weights = head(query, samples, valid)
        self.assertEqual(weights.dtype, torch.float32)
        self.assertEqual(output.dtype, query.dtype)
        torch.testing.assert_close(weights[:, 0, 1:].sum(-1), torch.tensor([.01]))
        torch.testing.assert_close(output[:, 1], query[:, 1], rtol=0, atol=0)

    def test_frontend_reconstructs_once_and_preserves_selection_and_boxes(self):
        model, run, _ = self.make_frontend()
        model.content_enabled = False
        reference = run(model)
        model.content_enabled = True
        with patch.object(model, '_structured_boundary_evidence',
                          wraps=model._structured_boundary_evidence) as sampler:
            output = run(model)
        self.assertEqual(sampler.call_count, 1)
        self.assertTrue(sampler.call_args.kwargs['return_samples'])
        for key in ('enc_logits', 'enc_boxes', 'boxes_unact'):
            torch.testing.assert_close(output[key], reference[key], rtol=0, atol=0)
        for key in ('ids', 'selected_local', 'selection_scores'):
            torch.testing.assert_close(output['pool'][key], reference['pool'][key], rtol=0, atol=0)
        pool = output['pool']
        expected, weights = model.content_head(pool['content_original'], pool['content_attention_samples'],
                                               pool['content_attention_valid'])
        torch.testing.assert_close(output['content'], expected, rtol=0, atol=0)
        torch.testing.assert_close(pool['content_attention_weights'], weights, rtol=0, atol=0)
        torch.testing.assert_close(pool['content_original'], reference['content'], rtol=0, atol=0)
        torch.testing.assert_close(pool['content_delta'], output['content'] - reference['content'], rtol=0, atol=0)
        self.assertFalse(pool['content_original'].requires_grad)
        self.assertFalse(output['boxes_unact'].requires_grad)

    def test_frontend_evidence_gradient_respects_detach_setting(self):
        for detach in (False, True):
            model, run, inputs = self.make_frontend(detach)
            output = run(model)
            samples = output['pool']['content_attention_samples']
            self.assertEqual(samples.requires_grad, not detach)
            if not detach:
                samples.retain_grad()
            output['content'].square().mean().backward()
            if detach:
                self.assertIsNone(inputs[1].grad)
            else:
                self.assertGreater(samples.grad.abs().sum(), 0)
                self.assertGreater(inputs[1].grad.abs().sum(), 0)
            for value in (inputs[0], inputs[2], inputs[3]):
                self.assertIsNone(value.grad)

    def test_default_mode_preserves_old_state_and_rejects_mixed_modes(self):
        for cls in (BoundaryScoreFrontEnd, DFINEBoundaryScore):
            self.assertIn('content_attention', inspect.signature(cls).parameters)
            self.assertFalse(inspect.signature(cls).parameters['content_attention'].default)
        torch.manual_seed(5)
        default = BoundaryScoreFrontEnd(hidden_dim=16, num_classes=4, evidence_dim=8)
        torch.manual_seed(5)
        explicit = BoundaryScoreFrontEnd(hidden_dim=16, num_classes=4, evidence_dim=8, content_attention=False)
        self.assertEqual(default.state_dict().keys(), explicit.state_dict().keys())
        self.assertFalse(any(key.startswith('content_head.') for key in default.state_dict()))
        explicit.load_state_dict(default.state_dict(), strict=True)
        for key in default.state_dict():
            torch.testing.assert_close(default.state_dict()[key], explicit.state_dict()[key], rtol=0, atol=0)
        for options in ({'use_query_content': False}, {'content_query_conditioned': True},
                        {'content_spatial_mode': 'centered'}, {'content_spatial_mode': 'mean'},
                        {'content_spatial_residual': True}, {'query_conditioned': True}):
            arguments = dict(use_query_content=True, content_attention=True)
            arguments.update(options)
            with self.subTest(options=options), self.assertRaises(ValueError):
                BoundaryScoreFrontEnd(**arguments)

    def test_real_decoder_localization_reaches_attention_in_two_steps(self):
        self.assertIn('content_attention', inspect.signature(DFINEBoundaryScore).parameters)
        torch.manual_seed(27)
        model = DFINEBoundaryScore(
            nn.Identity(), FeatureEncoder(), tiny_decoder(), hidden_dim=8,
            query_pool_size=360, query_evidence_dim=8, checkpoint_strips=False,
            use_query_content=True, content_attention=True, detach_content_evidence=False,
        ).train()
        with torch.no_grad():
            model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in model.decoder.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
        optimizer = torch.optim.SGD(model.frontend.content_head.parameters(), lr=.1)
        features = torch.randn(1, 16, 20, 20)
        targets = [{'labels': torch.tensor([1]), 'boxes': torch.tensor([[.5, .5, .2, .2]])}]
        for step in range(2):
            model.zero_grad(set_to_none=True)
            output = model(features, targets)
            F.l1_loss(output['pred_boxes'], torch.full_like(output['pred_boxes'], .3)).backward()
            for projection in ('key_projection', 'value_projection'):
                gradient = getattr(model.frontend.content_head, projection).weight.grad
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.abs().sum(), 0)
            gradient = model.frontend.content_head.query_projection.weight.grad
            self.assertEqual(bool(gradient.count_nonzero()), step > 0)
            optimizer.step()


if __name__ == '__main__':
    unittest.main()
