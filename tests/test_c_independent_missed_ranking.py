import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector
from test_c_qualified_missed_ranking import ranking_case


class IndependentMissedRankingTest(unittest.TestCase):
    def test_joint_head_zero_exact_and_nonzero_only_changes_selection(self):
        from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd
        from tools.c_independent_missed_ranking import install_independent_missed_head, IndependentMissedCapture
        full_head = install_independent_missed_head(BoundaryScoreFrontEnd())
        self.assertEqual(sum(parameter.numel() for parameter in full_head.parameters()), 9281)
        torch.manual_seed(6)
        model = TinyPoolDetector().eval().requires_grad_(False)
        with torch.no_grad():
            original = model()
        original_pool = model.last_pool
        original_keys = set(model.state_dict())
        head = install_independent_missed_head(model)
        with IndependentMissedCapture(model) as capture, torch.no_grad():
            zero = model()
            for key in ('pred_boxes', 'pred_logits'):
                self.assertTrue(torch.equal(original[key], zero[key]))
            for key in original_pool:
                self.assertTrue(torch.equal(original_pool[key], capture.pool[key]), key)
            raw, fused = capture.raw_evidence, capture.fused_evidence
            head.projection[-1].weight.copy_(torch.linspace(-100., 100., 32).unsqueeze(0))
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                model()
                self.assertEqual(sampling.call_count, 1)
            for key in ('ids', 'boxes', 'base_logits', 'logits', 'memory'):
                self.assertTrue(torch.equal(original_pool[key], capture.pool[key]), key)
            self.assertTrue(torch.equal(original_pool['logits'].argmax(-1), capture.pool['logits'].argmax(-1)))
            self.assertFalse(torch.equal(original_pool['selected_local'].sort().values,
                                         capture.pool['selected_local'].sort().values))
            self.assertTrue(torch.equal(raw, capture.raw_evidence))
            self.assertTrue(torch.equal(fused, capture.fused_evidence))
            selected = capture.pool['selected_local']
            selected_evidence = raw.gather(1, selected[..., None].expand(-1, -1, raw.shape[-1]))
            self.assertTrue(torch.equal(selected_evidence.reshape(1, 300, 4, 3, 4),
                                        capture.pool['selected_boundary_evidence']))
            head.enabled = False
            off = model()
            for key in ('pred_boxes', 'pred_logits'):
                self.assertTrue(torch.equal(original[key], off[key]))
        self.assertTrue(all(name.startswith('frontend.quality_rank_head.')
                            for name in set(model.state_dict()) - original_keys))

    def test_negative_uses_actual_selection_scores_not_original_c_logits(self):
        from tools.c_independent_missed_ranking import build_independent_missed_pairs
        from tools.c_qualified_missed_ranking import build_qualified_missed_pairs
        pool, output, targets, indices = ranking_case()
        pool['selection_scores'] = pool['logits'].amax(-1).clone()
        pool['selection_scores'][0, 7] = .15
        pool['selected_local'] = pool['selection_scores'].argsort(descending=True, stable=True)[:, :5]
        old = build_qualified_missed_pairs(pool, output, targets, indices)
        new = build_independent_missed_pairs(pool, output, targets, indices)
        self.assertEqual(old['neg_pool_indices'].tolist(), [8, 8])
        self.assertEqual(new['neg_pool_indices'].tolist(), [7, 7])
        for key in ('batch_indices', 'pos_pool_indices', 'pos_labels'):
            self.assertTrue(torch.equal(old[key], new[key]))

    def test_shadow_proxy_matches_actual_rank_and_gradient_only_reaches_head(self):
        from tools.c_independent_missed_ranking import (
            install_independent_missed_head, IndependentMissedCapture, independent_proxy_logits)
        torch.manual_seed(7)
        model = TinyPoolDetector().eval().requires_grad_(False)
        head = install_independent_missed_head(model)
        with torch.no_grad():
            head.projection[-1].weight.normal_(std=.1)
        with IndependentMissedCapture(model) as capture:
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                with torch.no_grad():
                    model()
                actual_pool = capture.pool
                inputs = capture.inputs()
                self.assertFalse(any(value.requires_grad for value in inputs))
                live_scores = head(*inputs)
                proxy = independent_proxy_logits(actual_pool['logits'], live_scores)
                self.assertEqual(sampling.call_count, 1)
            self.assertIs(capture.pool, actual_pool)
            self.assertTrue(torch.equal(live_scores, actual_pool['selection_scores']))
            self.assertTrue(torch.allclose(proxy.amax(-1), actual_pool['selection_scores'], atol=1e-6, rtol=1e-6))
            proxy.square().mean().backward()
            self.assertTrue(any(parameter.grad is not None and bool(parameter.grad.abs().sum())
                                for parameter in head.parameters()))
            for name, parameter in model.named_parameters():
                if not name.startswith('frontend.quality_rank_head.'):
                    self.assertIsNone(parameter.grad, name)
        self.assertIsNone(capture.pool)


if __name__ == '__main__':
    unittest.main()
