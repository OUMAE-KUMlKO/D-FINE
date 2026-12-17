from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_c_native_score_anchor import TinyPoolDetector
from tools.c_independent_missed_ranking import install_independent_missed_head, IndependentMissedCapture
from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext
from tools.train_c_actual_swap_feedback_pair import (
    snapshot_first_forward, probe_forward, shadow_from_first, apply_updates,
)


class ActualSwapFeedbackDriverTest(unittest.TestCase):
    def test_probe_retains_first_snapshot_and_backward_only_trains_head(self):
        torch.manual_seed(15)
        model = TinyPoolDetector().eval().requires_grad_(False)
        head = install_independent_missed_head(model).eval()
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.)
        with IndependentMissedCapture(model) as capture, QualifiedSwapContext(model) as swap:
            with torch.no_grad():
                first = snapshot_first_forward(capture, model())
            selected = first['pool']['selected_local'].clone()
            override = selected.clone()
            free = torch.ones(400, dtype=torch.bool)
            free[selected[0]] = False
            override[0, -1] = torch.where(free)[0][0]
            with patch('tools.train_c_actual_swap_feedback_pair.detector_forward',
                       side_effect=lambda current, images, inspect: (current(), None)):
                probe, checks = probe_forward(model, capture, swap, None, first, override, True)
            self.assertIsNone(swap.selected_override)
            self.assertTrue(checks['second_forward_original_pool_and_evidence_exact'])
            self.assertTrue(torch.equal(first['pool']['selected_local'], selected))
            self.assertTrue(torch.equal(capture.pool['selected_local'], override))
            self.assertFalse(torch.equal(probe['pred_boxes'], first['output']['pred_boxes']))
            self.assertFalse(probe['pred_boxes'].requires_grad)
            with patch.object(capture, 'inputs', side_effect=AssertionError('Second cache is not the training input')):
                scores, _, errors = shadow_from_first(head, first)
            self.assertEqual(errors['actual_shadow_score_max_abs_error'], 0.)
            loss = torch.nn.functional.softplus(scores[0, selected[0, -1]]-scores[0, override[0, -1]])
            loss.backward()
            self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
            self.assertGreater(float(head.projection[-1].weight.grad.norm()), 0.)
            with patch.object(optimizer, 'step', wraps=optimizer.step) as step:
                apply_updates({'feedback': optimizer}, {'feedback': True})
                self.assertEqual(step.call_count, 1)

    def test_empty_feedback_does_not_advance_adam_while_control_updates(self):
        parameters = {name: torch.nn.Parameter(torch.tensor(1.)) for name in ('control', 'feedback')}
        optimizers = {name: torch.optim.AdamW([parameter], lr=.01, weight_decay=0.)
                      for name, parameter in parameters.items()}
        for name, parameter in parameters.items():
            parameter.grad = torch.ones_like(parameter)
            optimizers[name].step()
        before = parameters['feedback'].detach().clone()
        parameters['control'].grad = torch.ones_like(parameters['control'])
        parameters['feedback'].grad = torch.zeros_like(parameters['feedback'])
        apply_updates(optimizers, dict(control=True, feedback=False))
        self.assertTrue(torch.equal(parameters['feedback'], before))
        self.assertEqual(int(optimizers['control'].state[parameters['control']]['step']), 2)
        self.assertEqual(int(optimizers['feedback'].state[parameters['feedback']]['step']), 1)
        swap = SimpleNamespace(selected_override=None)
        with patch('tools.train_c_actual_swap_feedback_pair.detector_forward', side_effect=RuntimeError('probe failed')):
            with self.assertRaisesRegex(RuntimeError, 'probe failed'):
                probe_forward(None, None, swap, None, {}, torch.tensor([[0]]), True)
        self.assertIsNone(swap.selected_override)


if __name__ == '__main__':
    unittest.main()
