"""Fixed boundary mass keeps relative attention learnable without a shutoff logit."""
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


class FixedMassAttentionTest(unittest.TestCase):
    def make_head(self, rho=.01):
        self.assertIn('fixed_boundary_mass', inspect.signature(BoundaryAttentionQueryHead).parameters)
        return BoundaryAttentionQueryHead(hidden_dim=16, evidence_dim=8, value_dim=16,
                                          fixed_boundary_mass=rho)

    def inputs(self):
        query = torch.randn(1, 3, 16)
        keys = torch.randn(1, 3, 4, 3, 3, 8, requires_grad=True)
        values = torch.randn(1, 3, 4, 3, 3, 16, requires_grad=True)
        valid = torch.ones(1, 3, 4, 3, 3, dtype=torch.bool)
        valid[:, 1, 1:] = False
        valid[:, 2] = False
        return query, keys, valid, values

    def test_v256_initial_state_is_identical_and_initial_output_matches_global_attention(self):
        self.assertIn('fixed_boundary_mass', inspect.signature(BoundaryAttentionQueryHead).parameters)
        torch.manual_seed(0)
        original = BoundaryAttentionQueryHead(value_dim=256)
        torch.manual_seed(0)
        fixed = BoundaryAttentionQueryHead(value_dim=256, fixed_boundary_mass=.01)
        self.assertEqual(fixed.fixed_boundary_mass, .01)
        self.assertEqual(original.state_dict().keys(), fixed.state_dict().keys())
        for name, value in original.state_dict().items():
            torch.testing.assert_close(value, fixed.state_dict()[name], rtol=0, atol=0)
        self.assertTrue(original.semantic_bias.requires_grad)
        self.assertFalse(fixed.semantic_bias.requires_grad)
        self.assertTrue(all(p.requires_grad for n, p in fixed.named_parameters() if n != 'semantic_bias'))
        query = torch.randn(1, 3, 256)
        keys = torch.randn(1, 3, 4, 3, 3, 32)
        values = torch.randn(1, 3, 4, 3, 3, 256)
        valid = torch.ones(1, 3, 4, 3, 3, dtype=torch.bool)
        valid[:, 1, 1:] = False
        valid[:, 2] = False
        expected, expected_weights = original(query, keys, valid, values)
        actual, actual_weights = fixed(query, keys, valid, values)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(actual_weights, expected_weights, rtol=1e-6, atol=1e-7)

    def test_relative_attention_learns_while_boundary_mass_stays_fixed(self):
        torch.manual_seed(14)
        head = self.make_head()
        query, keys, valid, values = self.inputs()
        optimizer = torch.optim.SGD((p for p in head.parameters() if p.requires_grad), lr=.3)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            output, weights = head(query, keys, valid, values)
            torch.testing.assert_close(weights[:, :2, 1:].sum(-1), torch.full((1, 2), .01))
            torch.testing.assert_close(weights[:, :2, 0], torch.full((1, 2), .99))
            self.assertEqual(weights[:, 2, 0], 1)
            self.assertEqual(weights[:, 2, 1:].count_nonzero(), 0)
            F.mse_loss(output, torch.full_like(output, .3)).backward()
            self.assertGreater(head.key_projection.weight.grad.abs().sum(), 0)
            self.assertGreater(head.value_projection.weight.grad.abs().sum(), 0)
            self.assertIsNone(head.semantic_bias.grad)
            if step:
                self.assertGreater(weights[0, 0, 1:].max() - weights[0, 0, 1:].min(), 0)
            optimizer.step()

    def test_common_key_shift_and_semantic_bias_do_not_change_fixed_attention(self):
        torch.manual_seed(18)
        head = self.make_head()
        with torch.no_grad():
            head.key_projection.weight.normal_(std=.3)
            head.side_position.normal_(std=.2)
        query, keys, valid, values = self.inputs()
        before, before_weights = head(query, keys, valid, values)
        with torch.no_grad():
            head.side_position.add_(torch.randn(1, head.query_projection.out_features))
            head.semantic_bias.add_(1000)
        after, after_weights = head(query, keys, valid, values)
        torch.testing.assert_close(after, before, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(after_weights, before_weights, rtol=1e-5, atol=1e-8)

    def test_invalid_tokens_have_finite_zero_gradients_and_all_invalid_returns_original_query(self):
        head = self.make_head()
        query, keys, valid, values = self.inputs()
        keys = keys.detach().masked_fill(~valid[..., None], float('nan')).requires_grad_()
        values = values.detach().masked_fill(~valid[..., None], float('nan')).requires_grad_()
        with torch.no_grad():
            head.key_projection.weight.normal_(std=.1)
        output, weights = head(query, keys, valid, values)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(weights).all())
        torch.testing.assert_close(output[:, 2], query[:, 2], rtol=0, atol=0)
        self.assertEqual(weights[..., 1:].masked_select(~valid.flatten(2)).count_nonzero(), 0)
        output.square().mean().backward()
        for sample in (keys, values):
            self.assertTrue(torch.isfinite(sample.grad).all())
            self.assertEqual(sample.grad.masked_select(~valid[..., None]).count_nonzero(), 0)
            self.assertGreater(sample.grad[valid].abs().sum(), 0)
        for parameter in head.parameters():
            if parameter.requires_grad:
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_disabled_option_preserves_old_global_competition_and_validates_fixed_mode(self):
        for cls in (BoundaryScoreFrontEnd, DFINEBoundaryScore):
            self.assertIn('content_attention_fixed_mass', inspect.signature(cls).parameters)
            self.assertIsNone(inspect.signature(cls).parameters['content_attention_fixed_mass'].default)
        torch.manual_seed(9)
        default = BoundaryAttentionQueryHead(hidden_dim=16, evidence_dim=8, value_dim=16)
        torch.manual_seed(9)
        explicit = self.make_head(None)
        query, keys, valid, values = self.inputs()
        before, weights = default(query, keys, valid, values)
        other, other_weights = explicit(query, keys, valid, values)
        torch.testing.assert_close(before, other, rtol=0, atol=0)
        torch.testing.assert_close(weights, other_weights, rtol=0, atol=0)
        with torch.no_grad():
            explicit.semantic_bias.add_(1)
        _, changed_weights = explicit(query, keys, valid, values)
        self.assertTrue((changed_weights[:, :2, 1:].sum(-1) < .01).all())
        for rho in (0., 1., -.1, 1.1, float('nan'), float('inf')):
            with self.subTest(rho=rho), self.assertRaises(ValueError):
                self.make_head(rho)
            with self.subTest(frontend_rho=rho), self.assertRaises(ValueError):
                BoundaryScoreFrontEnd(use_query_content=True, content_attention=True,
                                      content_attention_fixed_mass=rho)
        with self.assertRaises(ValueError):
            BoundaryScoreFrontEnd(content_attention_fixed_mass=.01)

    def test_frontend_preserves_v256_initial_state_selection_boxes_sampling_and_off(self):
        old, run, _ = spatial_case()
        models = []
        for rho in (None, .01):
            torch.manual_seed(0)
            model = BoundaryScoreFrontEnd(
                hidden_dim=16, num_classes=4, pool_size=360, evidence_dim=8,
                use_query_content=True, content_attention=True,
                content_attention_value_source='feature', content_attention_fixed_mass=rho,
                detach_content_evidence=False,
            )
            model.load_state_dict({k: v for k, v in old.state_dict().items()
                                   if not k.startswith('content_head.')}, strict=False)
            models.append(model)
        original, fixed = models
        self.assertEqual(fixed.content_attention_fixed_mass, .01)
        for name, value in original.state_dict().items():
            torch.testing.assert_close(value, fixed.state_dict()[name], rtol=0, atol=0)
        reference = run(original)
        with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sample:
            actual = run(fixed)
        self.assertEqual(sample.call_count, 2)
        torch.testing.assert_close(actual['content'], reference['content'], rtol=1e-6, atol=1e-6)
        for key in ('enc_logits', 'enc_boxes', 'boxes_unact'):
            torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)
        for key in ('ids', 'selected_local', 'selection_scores', 'content_attention_value_samples'):
            torch.testing.assert_close(actual['pool'][key], reference['pool'][key], rtol=0, atol=0)
        self.assertFalse(actual['boxes_unact'].requires_grad)
        self.assertFalse(actual['pool']['content_original'].requires_grad)
        fixed.content_enabled = False
        with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sample:
            off = run(fixed)
        self.assertEqual(sample.call_count, 1)
        torch.testing.assert_close(off['content'], reference['pool']['content_original'], rtol=0, atol=0)
        self.assertEqual(off['pool']['content_attention_weights'][..., 1:].count_nonzero(), 0)
        torch.testing.assert_close(off['pool']['content_attention_weights'][..., 0], torch.ones(1, 300))

    def test_native_decoder_localization_reaches_fixed_attention_in_two_steps(self):
        self.assertIn('content_attention_fixed_mass', inspect.signature(DFINEBoundaryScore).parameters)
        torch.manual_seed(27)
        model = DFINEBoundaryScore(
            nn.Identity(), FeatureEncoder(), tiny_decoder(), hidden_dim=8,
            query_pool_size=360, query_evidence_dim=8, checkpoint_strips=False,
            use_query_content=True, content_attention=True,
            content_attention_value_source='feature', content_attention_fixed_mass=.01,
            detach_content_evidence=False,
        ).train()
        with torch.no_grad():
            model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for bbox_head in model.decoder.dec_bbox_head:
                bbox_head.layers[-1].weight.normal_(std=.03)
        captured = {}

        def capture(_module, _inputs, output):
            captured.update(output['pool'])
            captured['content_attention_samples'].retain_grad()
            captured['content_attention_value_samples'].retain_grad()

        handle = model.frontend.register_forward_hook(capture)
        optimizer = torch.optim.SGD((p for p in model.frontend.content_head.parameters() if p.requires_grad), lr=.1)
        features = torch.randn(1, 16, 20, 20, requires_grad=True)
        targets = [{'labels': torch.tensor([1]), 'boxes': torch.tensor([[.5, .5, .2, .2]])}]
        try:
            for step in range(2):
                model.zero_grad(set_to_none=True)
                output = model(features, targets)
                F.l1_loss(output['pred_boxes'], torch.full_like(output['pred_boxes'], .3)).backward()
                head = model.frontend.content_head
                for parameter in (head.key_projection.weight, head.value_projection.weight):
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(parameter.grad.abs().sum(), 0)
                key_grad = captured['content_attention_samples'].grad
                value_grad = captured['content_attention_value_samples'].grad
                self.assertTrue(torch.isfinite(key_grad).all())
                self.assertTrue(torch.isfinite(value_grad).all())
                self.assertGreater(value_grad.abs().sum(), 0)
                self.assertEqual(bool(key_grad.count_nonzero()), step > 0)
                self.assertEqual(bool(head.query_projection.weight.grad.count_nonzero()), step > 0)
                self.assertIsNone(head.semantic_bias.grad)
                has_valid = captured['content_attention_valid'].flatten(2).any(-1)
                mass = captured['content_attention_weights'][..., 1:].sum(-1)
                torch.testing.assert_close(mass[has_valid], torch.full_like(mass[has_valid], .01))
                optimizer.step()
        finally:
            handle.remove()


if __name__ == '__main__':
    unittest.main()
