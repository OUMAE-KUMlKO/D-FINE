import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector


class CandidateExplorationTest(unittest.TestCase):
    def test_contexts_share_deterministic_probes_at_identical_positions(self):
        from tools.c_candidate_exploration import CandidateExplorationSelector
        selector = CandidateExplorationSelector()
        self.assertEqual(sum(p.numel() for p in selector.parameters()), 0)
        self.assertFalse(selector.enabled)
        self.assertFalse(selector.class_aware)
        scores = torch.arange(1200, 0, -1, dtype=torch.float32)[None]
        selector.set_probe(42)
        ranked_a = selector(scores, None, None)
        selected_a = selector.last_selected.clone()
        probe_a = selector.last_probe_pool_indices.clone()
        self.assertTrue(torch.equal(selector.last_original_selected, torch.arange(300)[None]))
        self.assertTrue(torch.equal(selected_a[:, :240], torch.arange(240)[None]))
        self.assertTrue(torch.equal(selected_a[:, 240:], probe_a))
        self.assertEqual(len(torch.unique(selected_a)), 300)
        for segment in range(3):
            self.assertEqual(int(((probe_a >= 300 + segment * 300)
                                  & (probe_a < 600 + segment * 300)).sum()), 20)
        selector.mode = 'B'
        ranked_b = selector(scores, None, None)
        selected_b = selector.last_selected.clone()
        self.assertEqual(len(torch.unique(selected_b)), 300)
        self.assertTrue(torch.equal(selector.last_probe_pool_indices, probe_a))
        self.assertTrue(torch.equal(selected_b[:, 240:], probe_a))
        self.assertTrue(torch.equal(selected_b[:, :210], torch.arange(210)[None]))
        self.assertTrue(bool((selected_b[:, 210:240] >= 300).all()))
        self.assertFalse(bool(torch.isin(selected_b[:, 210:240], probe_a).any()))
        self.assertFalse(bool(torch.isin(selected_b, torch.arange(210, 300)).any()))
        for ranked, selected in ((ranked_a, selected_a), (ranked_b, selected_b)):
            self.assertTrue(torch.equal(ranked.argsort(dim=1, descending=True, stable=True)[:, :300], selected))
        selector.set_probe(9)
        selector(scores, None, None)
        selector.set_probe(42)
        selector.mode = 'A'
        self.assertTrue(torch.equal(selector(scores, None, None), ranked_a))

    def test_real_frontend_gathers_follow_forced_selection_and_off_is_exact(self):
        from tools.c_candidate_exploration import CandidateExplorationSelector
        torch.manual_seed(12)
        model = TinyPoolDetector()
        model.frontend.export_boundary_spatial = True
        original = model()
        original_pool = model.last_pool
        selector = CandidateExplorationSelector()
        model.frontend.quality_rank_head = selector
        selector.set_probe(42)
        selector.enabled = True
        encoded, front_outputs = [], []
        handles = [model.frontend.boundary_encoder.register_forward_pre_hook(
            lambda _module, args: encoded.append(args[0])),
            model.frontend.register_forward_hook(lambda _module, _args, output: front_outputs.append(output))]
        for mode in ('A', 'B'):
            selector.mode = mode
            with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sampler:
                model()
                self.assertEqual(sampler.call_count, 1)
            pool, front = model.last_pool, front_outputs[-1]
            selected = selector.last_selected
            self.assertTrue(torch.equal(pool['selected_local'], selected))
            self.assertTrue(torch.equal(pool['logits'], original_pool['logits']))
            self.assertTrue(torch.equal(pool['selected_boundary_evidence'].flatten(2),
                encoded[-1].gather(1, selected[..., None].expand(-1, -1, 48))))
            self.assertTrue(torch.equal(front['content'],
                pool['memory'].gather(1, selected[..., None].expand(-1, -1, 16))))
            self.assertTrue(torch.equal(front['boxes_unact'],
                pool['coarse_unact'].gather(1, selected[..., None].expand(-1, -1, 4))))
        for handle in handles:
            handle.remove()
        selector.enabled = False
        restored = model()
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(torch.equal(original[key], restored[key]), key)
        self.assertTrue(torch.equal(original_pool['selected_local'], model.last_pool['selected_local']))


if __name__ == '__main__':
    unittest.main()
