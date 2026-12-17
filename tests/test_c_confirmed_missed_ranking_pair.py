import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch

from test_c_native_score_anchor import TinyPoolDetector
from tools.c_independent_missed_ranking import install_independent_missed_head, IndependentMissedCapture
from tools.c_confirmed_missed_ranking import QualifiedSwapContext
from tools.train_c_confirmed_missed_ranking_pair import snapshot_first_forward, probe_forward, shadow_from_first
from tools.train_g5_cache_adaptation_pair import snapshot_frozen_state, check_frozen_state


class ConfirmedProbeRunnerTest(unittest.TestCase):
    def test_two_forwards_keep_first_training_inputs_and_only_one_head_update(self):
        torch.manual_seed(15)
        model = TinyPoolDetector().eval().requires_grad_(False)
        frozen = snapshot_frozen_state(model)
        head = install_independent_missed_head(model).eval()
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.)
        before = {key: value.clone() for key, value in head.state_dict().items()}
        with IndependentMissedCapture(model) as capture, QualifiedSwapContext(model) as swap:
            with torch.no_grad():
                first = snapshot_first_forward(capture, model())
            original_selected = first['pool']['selected_local'].clone()
            override = original_selected.clone()
            free = torch.ones(400, dtype=torch.bool)
            free[override[0]] = False
            override[0, 0] = torch.where(free)[0][0]
            with patch('tools.train_c_confirmed_missed_ranking_pair.detector_forward',
                       side_effect=lambda current, images, inspect: (current(), None)) as forward:
                probe, checks = probe_forward(model, capture, swap, None, first, override, inspect=True)
            self.assertEqual(forward.call_count, 1)
            self.assertIsNone(swap.selected_override)
            self.assertTrue(checks['second_forward_original_pool_and_evidence_exact'])
            self.assertTrue(torch.equal(first['pool']['selected_local'], original_selected))
            self.assertTrue(torch.equal(capture.pool['selected_local'], override))
            self.assertFalse(torch.equal(probe['pred_boxes'], first['output']['pred_boxes']))
            self.assertTrue(all(torch.equal(value, head.state_dict()[key]) for key, value in before.items()))
            with patch.object(capture, 'inputs', side_effect=AssertionError('Do not read second-forward inputs')):
                scores, proxy, errors = shadow_from_first(head, first)
            self.assertEqual(errors['actual_shadow_score_max_abs_error'], 0.)
            self.assertLessEqual(errors['proxy_max_vs_actual_score_max_abs_error'], 1e-6)
            proxy.square().mean().backward()
            with patch.object(optimizer, 'step', wraps=optimizer.step) as step:
                optimizer.step()
                self.assertEqual(step.call_count, 1)
        self.assertTrue(any(not torch.equal(value, head.state_dict()[key]) for key, value in before.items()))
        check_frozen_state(model, frozen)

    def test_probe_error_clears_selection_override(self):
        swap = SimpleNamespace(selected_override=None)
        with patch('tools.train_c_confirmed_missed_ranking_pair.detector_forward', side_effect=RuntimeError('probe failed')):
            with self.assertRaisesRegex(RuntimeError, 'probe failed'):
                probe_forward(None, None, swap, None, {}, torch.tensor([[0]]), inspect=True)
        self.assertIsNone(swap.selected_override)


if __name__ == '__main__':
    unittest.main()
