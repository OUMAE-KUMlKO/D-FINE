"""G5 evidence reuse and query feedback at the first/second layer boundary."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

from src.zoo.dfine.g5_query_feedback import G5QueryFeedbackHead, pool_boundary_tokens
from src.zoo.dfine.boundary_score import DFINEBoundaryScore
from src.zoo.dfine.dfine_decoder import DFINETransformer
from src.zoo.dfine import strip_probability_head as strip_module
from test_boundary_first_sampling import Pyramid


class G5QueryFeedbackTests(unittest.TestCase):
    def test_pool_uses_posterior_and_only_supported_candidates(self):
        features = torch.tensor([[[[1., 3.], [5., 7.], [99., 99.]]]])
        logits = torch.tensor([[[0., 1., 20.]]])
        valid = torch.tensor([[[True, True, False]]])
        tokens, edges = pool_boundary_tokens(features, logits, valid, torch.tensor([True]))
        expected = (features[..., :2, :] * logits[..., :2].softmax(-1)[..., None]).sum(-2)
        torch.testing.assert_close(tokens, expected)
        self.assertTrue(edges.all())
        tokens, edges = pool_boundary_tokens(features, logits, valid, torch.tensor([False]))
        self.assertEqual(tokens.count_nonzero(), 0)
        self.assertFalse(edges.any())

    def test_head_identity_masking_and_two_step_gradient(self):
        torch.manual_seed(91)
        head = G5QueryFeedbackHead()
        self.assertEqual(sum(p.numel() for p in head.parameters()), 41216)
        self.assertEqual(len(head.state_dict()), 5)
        query, tokens = torch.randn(2, 3, 256), torch.randn(2, 3, 4, 64)
        valid = torch.ones(2, 3, 4, dtype=torch.bool)
        valid[0, 0] = False
        actual, attention = head(query, tokens, valid, return_attention=True)
        torch.testing.assert_close(actual, query, atol=0, rtol=0)
        self.assertEqual(attention.shape, (2, 3, 4, 4))
        self.assertEqual(attention[0, 0].count_nonzero(), 0)
        optimizer = torch.optim.SGD(head.parameters(), lr=.01)
        for step in range(2):
            optimizer.zero_grad()
            updated = head(query, tokens, valid)
            updated.square().mean().backward()
            self.assertGreater(head.output_projection.weight.grad.abs().sum(), 0)
            for name in ('query_projection', 'key_projection', 'value_projection'):
                grad = getattr(head, name).weight.grad
                self.assertTrue(torch.isfinite(grad).all())
                if step:
                    self.assertGreater(grad.abs().sum(), 0)
                else:
                    self.assertEqual(grad.count_nonzero(), 0)
            optimizer.step()
        torch.testing.assert_close(head(query, tokens, valid)[0, 0], query[0, 0], atol=0, rtol=0)

    @staticmethod
    def model(enabled):
        torch.manual_seed(32)
        decoder = DFINETransformer(
            num_classes=4, hidden_dim=16, num_queries=300, feat_channels=[16] * 3,
            feat_strides=[8, 16, 32], num_levels=3, num_layers=6, nhead=8,
            num_points=[3, 6, 3], dim_feedforward=32, num_denoising=4,
        )
        model = DFINEBoundaryScore(
            nn.Identity(), Pyramid(), decoder, hidden_dim=8, query_pool_size=360,
            query_evidence_dim=32, checkpoint_strips=False, first_sampling=True,
            g5_query_feedback=enabled,
        )
        with torch.no_grad():
            decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in decoder.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
        return model

    def test_real_decoder_identity_reuse_dn_and_final_box_gradient(self):
        base, model = self.model(False), self.model(True)
        missing = model.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(len(missing.missing_keys), 5)
        self.assertFalse(missing.unexpected_keys)
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.g5_query_feedback_head.parameters():
            p.requires_grad_(True)
        images = torch.randn(1, 16, 160, 192)
        targets = [{'boxes': torch.tensor([[.5, .5, .2, .2]]), 'labels': torch.tensor([1])}]
        records = []
        model.g5_query_feedback_observer = records.append
        for training in (False, True):
            base.train(training)
            model.train(training)
            torch.manual_seed(71)
            with torch.no_grad():
                expected = base(images, targets if training else None)
            torch.manual_seed(71)
            with patch.object(strip_module, 'encode_distribution_candidates',
                              wraps=strip_module.encode_distribution_candidates) as sample:
                actual = model(images, targets if training else None)
            self.assertEqual(sample.call_count, 6)
            self.assertEqual(records[-1]['tokens'].shape, (1, 300, 4, 8))
            self.assertEqual(records[-1]['updated_query'].shape, (1, 300, 16))
            for key in ('pred_boxes', 'pred_logits'):
                torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
            actual['pred_boxes'].square().sum().backward()
            self.assertGreater(model.g5_query_feedback_head.output_projection.weight.grad.abs().sum(), 0)
            self.assertTrue(all(p.grad is None for n, p in model.named_parameters()
                                if not n.startswith('g5_query_feedback_head.')))
            model.zero_grad(set_to_none=True)

        # Nonzero content feedback affects later predictions, not first-layer/DN input.
        with torch.no_grad():
            model.g5_query_feedback_head.output_projection.weight.normal_(std=.01)
        torch.manual_seed(71)
        changed = model(images, targets)
        for key in ('pred_boxes', 'pred_logits'):
            torch.testing.assert_close(changed['aux_outputs'][0][key], actual['aux_outputs'][0][key], atol=0, rtol=0)
            torch.testing.assert_close(changed['dn_outputs'][0][key], actual['dn_outputs'][0][key], atol=0, rtol=0)
        self.assertGreater((changed['pred_boxes'] - actual['pred_boxes']).abs().sum(), 0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
