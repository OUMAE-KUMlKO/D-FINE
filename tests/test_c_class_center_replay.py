import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_local_action_replay import make_model
from tools.c_class_center_replay import ClassCenterReplayContext, center_class_residual


class ClassCenterReplayTest(unittest.TestCase):
    def test_only_residual_is_centered_with_empty_classes(self):
        base = torch.tensor([[5., 3., 2., 1.]], dtype=torch.float64)
        learned = base + torch.tensor([[4., 2., -2., -4.]])
        classes = torch.tensor([[0, 0, 2, 2]])
        scores, means, counts, error = center_class_residual(base, learned, classes, 4)
        self.assertEqual(means.tolist(), [[3., 0., -3., 0.]])
        self.assertEqual(counts.tolist(), [[2, 0, 2, 0]])
        self.assertEqual(scores.tolist(), [[6., 2., 3., 0.]])
        self.assertEqual(error.tolist(), [0.])

    def test_pair_loss_and_gradient_invariant_to_class_centering(self):
        base = torch.tensor([[3., 2., 1., 0.]], dtype=torch.float64)
        residual = torch.tensor([[.4, .7, -.2, .8]], dtype=torch.float64, requires_grad=True)
        learned = base + residual
        scores, _, _, _ = center_class_residual(base, learned, torch.tensor([[0, 0, 1, 1]]), 2)
        raw_loss = F.softplus(-(learned[:, 1]-learned[:, 0])).sum()
        centered_loss = F.softplus(-(scores[:, 1]-scores[:, 0])).sum()
        self.assertTrue(torch.allclose(raw_loss, centered_loss, atol=1e-14, rtol=0))
        raw_grad = torch.autograd.grad(raw_loss, residual, retain_graph=True)[0]
        centered_grad = torch.autograd.grad(centered_loss, residual)[0]
        self.assertTrue(torch.allclose(raw_grad, centered_grad, atol=1e-14, rtol=0))

    def test_zero_head_all_modes_exact_and_context_restores(self):
        model, head = make_model()
        head.enabled = False
        baseline = model()
        with ClassCenterReplayContext(model) as context:
            for mode in ('original', 'global', 'centered'):
                context.mode = mode
                current = model()
                for key in ('pred_logits', 'pred_boxes'):
                    self.assertTrue(torch.equal(baseline[key], current[key]))
                self.assertTrue(torch.equal(context.source_selected, context.actual_selected))
        self.assertFalse(head.enabled)
        self.assertEqual(len(head._forward_hooks), 0)
        self.assertEqual(len(model.frontend._forward_hooks), 0)

    def test_centered_regathers_complete_tuples_before_consumers(self):
        model, head = make_model()
        with torch.no_grad():
            head.projection[-1].weight.copy_(torch.linspace(-10., 10., 32)[None])
        seen = []
        downstream = model.frontend.register_forward_hook(lambda _m,_a,o:seen.append(o))
        with ClassCenterReplayContext(model, mode='centered') as context, torch.no_grad():
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                model()
                self.assertEqual(sampling.call_count, 1)
            self.assertIs(seen[-1], context.output)
            self.assertTrue(torch.equal(context.actual_selected,
                context.centered_scores.argsort(dim=1, descending=True, stable=True)[:, :300]))
            for key, source in (('content', 'memory'), ('boxes_unact', 'coarse_unact')):
                value = context.pool[source]
                expected = value.gather(1, context.actual_selected[..., None].expand(-1, -1, value.shape[-1]))
                self.assertTrue(torch.equal(context.output[key], expected))
                self.assertFalse(context.output[key].requires_grad)
            evidence = context.raw_evidence
            expected = evidence.gather(1, context.actual_selected[..., None].expand(-1, -1, evidence.shape[-1]))
            self.assertTrue(torch.equal(context.pool['selected_boundary_evidence'].flatten(2), expected))
            self.assertTrue(torch.equal(context.pool['selection_scores'], context.centered_scores))
            self.assertTrue(torch.equal(context.original_pool['selection_scores'], context.learned_scores))
            self.assertTrue(context.retained_tuple_exact)
            self.assertLessEqual(float(context.gap_error.max()), 1e-5)
        downstream.remove()

    def test_global_mode_matches_direct_head(self):
        model, head = make_model()
        with torch.no_grad():
            head.projection[-1].weight.fill_(.2)
        direct = model()
        with ClassCenterReplayContext(model, mode='global') as context:
            replay = model()
            for key in ('pred_logits', 'pred_boxes'):
                self.assertTrue(torch.equal(direct[key], replay[key]))
            self.assertIs(context.output, context.original_output)


if __name__ == '__main__':
    unittest.main()
