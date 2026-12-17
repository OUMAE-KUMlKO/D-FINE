from unittest.mock import patch
from types import SimpleNamespace
import unittest

import torch

from test_c_native_score_anchor import TinyPoolDetector
from tools.c_independent_missed_ranking import IndependentMissedCapture
from tools.c_quality_rank_head import CQualityRankHead
from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext
from tools.train_c_broad_confirmed_pair import (
    attached_head, snapshot_first, probe_forward, shadow_from_first, confirmed_identities, build_head,
)


class BroadConfirmedDriverTest(unittest.TestCase):
    def test_production_head_constructor_with_frozen_dependency(self):
        head = build_head(SimpleNamespace(evidence_dim=32, hidden_dim=256, num_classes=10),
                          torch.device('cpu'))
        self.assertEqual(sum(p.numel() for p in head.parameters()), 9281)
        base = torch.randn(1, 5)
        scores = head(base, torch.randn(1, 5, 32), torch.randn(1, 5, 256))
        self.assertTrue(torch.equal(scores, base))
        self.assertFalse(head.training)

    def test_external_head_uses_first_teacher_input_after_probe(self):
        torch.manual_seed(17)
        model = TinyPoolDetector().eval().requires_grad_(False)
        head = CQualityRankHead(model.frontend.evidence_dim, hidden_dim=model.frontend.hidden_dim,
                                mode='joint_mlp').eval()
        with IndependentMissedCapture(model) as capture, QualifiedSwapContext(model) as swap:
            with torch.no_grad():
                original = model()
                first = snapshot_first(capture, original)
            selected = first['pool']['selected_local'].clone()
            override = selected.clone()
            override[0, -1] = next(i for i in range(400) if i not in selected[0])
            with patch('tools.train_c_broad_confirmed_pair.detector_forward',
                       side_effect=lambda current, images, inspect: (current(), None)):
                probe_forward(model, capture, swap, None, first, override, True)
            self.assertIsNone(swap.selected_override)
            self.assertTrue(torch.equal(first['pool']['selected_local'], selected))
            self.assertTrue(torch.equal(capture.pool['selected_local'], override))
            with torch.no_grad():
                head.projection[-1].bias.fill_(.4)
            scores, proxy, error = shadow_from_first(head, first)
            self.assertLessEqual(error, 1e-6)
            self.assertFalse(torch.equal(scores, first['pool']['selection_scores']))
            self.assertTrue(torch.allclose(proxy.amax(-1), scores, atol=1e-6, rtol=0))
            scores.sum().backward()
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            self.assertGreater(float(head.projection[-1].weight.grad.norm()), 0.)

    def test_head_cleanup_and_extra_deduplication(self):
        model = TinyPoolDetector().eval()
        head = CQualityRankHead(32, mode='joint_mlp')
        existed = hasattr(model.frontend, 'quality_rank_head')
        previous = getattr(model.frontend, 'quality_rank_head', None)
        with self.assertRaisesRegex(RuntimeError, 'evaluation failed'):
            with attached_head(model, head):
                self.assertIs(model.frontend.quality_rank_head, head)
                raise RuntimeError('evaluation failed')
        self.assertEqual(hasattr(model.frontend, 'quality_rank_head'), existed)
        self.assertIs(getattr(model.frontend, 'quality_rank_head', None), previous)
        pairs = dict(batch_indices=torch.tensor([0, 0, 1]),
            pos_pool_indices=torch.tensor([1, 2, 1]), gt_indices=torch.tensor([7, 7, 8]),
            qualified=torch.tensor([False, False, True]))
        identities = confirmed_identities(pairs, [{'image_id': 9}, {'image_id': 10}],
                                         {'ids': torch.tensor([[100, 101, 102], [200, 201, 202]])})
        self.assertEqual(len(identities['extra_targets']), 1)
        self.assertEqual(len(identities['extra_candidates']), 2)
        self.assertEqual(len(identities['all_targets']), 2)


if __name__ == '__main__':
    unittest.main()
