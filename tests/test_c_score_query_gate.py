import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

import test_c_native_score_anchor as fixture
from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd


class CScoreQueryGateTest(unittest.TestCase):
    def setUp(self):
        fixture.CNativeScoreAnchorTest.setUp(self)

    def test_zero_initialization_is_exact_and_real_head_has_8224_parameters(self):
        from tools.c_score_query_gate import CScoreQueryGateContext, install_score_query_gate
        baseline = self.model()
        baseline_pool = self.model.last_pool
        head = install_score_query_gate(self.model)
        self.assertEqual(int(head.projection.weight.count_nonzero()), 0)
        self.assertEqual(int(head.projection.bias.count_nonzero()), 0)
        with CScoreQueryGateContext(self.model) as context:
            current = self.model()
            current_pool = self.model.last_pool
            self.assertEqual(float(context.last_stats['mean_abs_change']), 0.)
            self.assertEqual(float(context.last_stats['max_abs_change']), 0.)
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(torch.equal(baseline[key], current[key]), key)
        for key in ('ids', 'boxes', 'base_logits', 'logits', 'boundary_delta',
                    'selected_local', 'selected_boundary_evidence'):
            self.assertTrue(torch.equal(baseline_pool[key], current_pool[key]), key)
        actual = BoundaryScoreFrontEnd(hidden_dim=256, evidence_dim=32)
        self.assertEqual(sum(parameter.numel() for parameter in install_score_query_gate(actual).parameters()), 8224)

    def test_nonzero_gate_changes_scores_but_not_evidence_or_sampling_count(self):
        from tools.c_score_query_gate import CScoreQueryGateContext, install_score_query_gate
        head = install_score_query_gate(self.model)
        with torch.no_grad():
            head.projection.bias.fill_(.3)
            head.projection.weight[0, 0] = .6
        front = self.model.frontend
        evidence = []
        original = front._structured_boundary_evidence

        def observe(*args, **kwargs):
            result = original(*args, **kwargs)
            evidence.append(result.detach().clone())
            return result

        with patch.object(front, '_structured_boundary_evidence', observe), \
                patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sample:
            baseline = self.model()
            baseline_pool = self.model.last_pool
            with CScoreQueryGateContext(front) as context:
                self.model()
                gated_pool = self.model.last_pool
                self.assertGreater(float(context.last_stats['mean_abs_change']), 0.)
                context.enabled = False
                disabled = self.model()
            restored = self.model()
            self.assertEqual(sample.call_count, 4)  # One existing C image sample per forward.
        self.assertFalse(torch.equal(baseline_pool['logits'], gated_pool['logits']))
        self.assertTrue(torch.equal(baseline_pool['base_logits'], gated_pool['base_logits']))
        self.assertTrue(torch.equal(baseline_pool['ids'], gated_pool['ids']))
        self.assertTrue(torch.equal(baseline_pool['boxes'], gated_pool['boxes']))
        for observed in evidence[1:]:
            self.assertTrue(torch.equal(evidence[0], observed))
        selected = gated_pool['selected_local'][0]
        self.assertTrue(torch.equal(gated_pool['selected_boundary_evidence'], evidence[1][:, selected]))
        for output in (disabled, restored):
            for key in ('pred_logits', 'pred_boxes'):
                self.assertTrue(torch.equal(baseline[key], output[key]))

    def test_gate_learns_without_a_conditioning_gradient_to_pool_memory(self):
        from tools.c_score_query_gate import CScoreQueryGateContext, install_score_query_gate
        head = install_score_query_gate(self.model)
        with CScoreQueryGateContext(self.model):
            self.model()
            objective = self.model.last_pool['boundary_delta'].square().sum()
            gradients = torch.autograd.grad(objective,
                (head.projection.weight, head.projection.bias, self.model.memory, self.model.feature),
                allow_unused=True)
        self.assertGreater(float(gradients[0].norm()), 0.)
        self.assertGreater(float(gradients[1].norm()), 0.)
        self.assertIsNone(gradients[2])
        self.assertGreater(float(gradients[3].norm()), 0.)

    def test_exception_restores_original_method_and_projection_hooks(self):
        from tools.c_score_query_gate import CScoreQueryGateContext, install_score_query_gate
        install_score_query_gate(self.model)
        front = self.model.frontend
        method = front._structured_boundary_evidence
        had_override = '_structured_boundary_evidence' in vars(front)
        count = len(front.delta_projection._forward_pre_hooks)
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with CScoreQueryGateContext(front) as context:
                self.model()
                self.assertEqual(context.report()['calls'], 1)
                raise RuntimeError('intentional')
        self.assertEqual(front._structured_boundary_evidence, method)
        self.assertEqual('_structured_boundary_evidence' in vars(front), had_override)
        self.assertEqual(len(front.delta_projection._forward_pre_hooks), count)


if __name__ == '__main__':
    unittest.main()
