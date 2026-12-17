import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector
from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd


def tuple_task(context):
    return (context.output['content'].square().sum()
            +context.output['boxes_unact'].square().sum()
            +context.pool['selected_boundary_evidence'].square().sum())


class IndependentSelectionGradientTest(unittest.TestCase):
    def test_local_plan_uses_actual_ranking_and_original_c_classes(self):
        from tools.c_independent_selection_gradient import plan_independent_local_probe
        logits = torch.full((2, 304, 2), -10.)
        logits[:, :, 0] = torch.arange(304, 0, -1)/100
        actual_scores = logits.amax(-1).clone()
        actual_scores[:, 300] = 10.
        selected = actual_scores.argsort(dim=1, descending=True, stable=True)[:, :300]
        self.assertEqual(selected[0, -1].item(), 298)
        boxes = torch.tensor([.1, .1, .05, .05]).repeat(2, 304, 1)
        boxes[:, 298] = torch.tensor([.7, .7, .2, .2])
        boxes[0, [301, 303]] = boxes[0, 298].clone()
        pool = dict(logits=logits, selection_scores=actual_scores, boxes=boxes, selected_local=selected)
        override, pairs = plan_independent_local_probe(pool)
        self.assertEqual(pairs['batch_indices'].tolist(), [0])
        self.assertEqual(pairs['out_pool_indices'].tolist(), [298])
        self.assertEqual(pairs['in_pool_indices'].tolist(), [301])
        self.assertTrue(torch.equal(override[1], selected[1]))
        scores = actual_scores[0].clone()
        scores[301] = (scores[selected[0, -2]]+scores[selected[0, -1]])/2
        self.assertTrue(torch.equal(override[0], scores.argsort(descending=True, stable=True)[:300]))
        with self.assertRaisesRegex(ValueError, 'actual'):
            plan_independent_local_probe(dict(pool, selected_local=logits.amax(-1).argsort(
                dim=1, descending=True, stable=True)[:, :300]))

    def test_zero_head_and_bridge_preserve_native_predictions_and_sampling(self):
        from tools.c_independent_selection_gradient import (
            install_independent_selection_head, IndependentSelectionGradientContext,
        )
        full = BoundaryScoreFrontEnd(hidden_dim=256, num_classes=10, evidence_dim=32)
        self.assertEqual(sum(p.numel() for p in install_independent_selection_head(full).parameters()), 9281)
        torch.manual_seed(5)
        model = TinyPoolDetector().requires_grad_(False)
        baseline = model()
        head = install_independent_selection_head(model)
        with IndependentSelectionGradientContext(model, head, enabled=False) as context:
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                control = model()
                control_pool = context.pool
                context.enabled = True
                bridge = model()
                self.assertEqual(sampling.call_count, 2)
            for key in ('pred_logits', 'pred_boxes'):
                self.assertTrue(torch.equal(baseline[key], control[key]), key)
                self.assertTrue(torch.equal(control[key], bridge[key]), key)
            for key in control_pool:
                self.assertTrue(torch.equal(control_pool[key], context.pool[key]), key)
                self.assertFalse(context.original_pool[key].requires_grad, key)
            self.assertEqual(context.shadow_max_abs_error, 0.)
            self.assertEqual(context.proxy_max_abs_error, 0.)
            self.assertTrue(all(not value.requires_grad for value in context.inputs()))
        self.assertEqual(len(model.frontend._forward_hooks), 0)
        self.assertEqual(len(model.frontend.fusion._forward_hooks), 0)

    def test_task_updates_only_head_and_hidden_projection_participates_after_step_one(self):
        from tools.c_independent_selection_gradient import (
            install_independent_selection_head, IndependentSelectionGradientContext,
        )
        torch.manual_seed(5)
        model = TinyPoolDetector().requires_grad_(False)
        original = {key:value.clone() for key,value in model.state_dict().items()}
        head = install_independent_selection_head(model)
        optimizer = torch.optim.SGD(head.parameters(), lr=.01)
        with IndependentSelectionGradientContext(model, head, enabled=True) as context:
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                model()
                self.assertEqual(context.pairs['batch_indices'].numel(), 1)
                loss = tuple_task(context)
                signal = torch.autograd.grad(loss, context.live_scores, retain_graph=True)[0]
                self.assertGreater(float(signal.abs().sum()), 0.)
                loss.backward()
                self.assertGreater(float(head.projection[-1].weight.grad.abs().sum()), 0.)
                hidden_norm = float(head.projection[0].weight.grad.abs().sum())
                if step == 0:
                    self.assertEqual(hidden_norm, 0.)
                else:
                    self.assertGreater(hidden_norm, 0.)
                for parameter in head.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
                for name, parameter in model.named_parameters():
                    if 'quality_rank_head' not in name:
                        self.assertIsNone(parameter.grad, name)
                optimizer.step()
        state = model.state_dict()
        for key,value in original.items():
            self.assertTrue(torch.equal(value, state[key]), key)

    def test_nonzero_head_changes_only_ranking_and_control_has_zero_task_gradient(self):
        from tools.c_independent_selection_gradient import (
            install_independent_selection_head, IndependentSelectionGradientContext,
        )
        torch.manual_seed(5)
        model = TinyPoolDetector().requires_grad_(False)
        head = install_independent_selection_head(model)
        with IndependentSelectionGradientContext(model, head, enabled=False) as context:
            model()
            original = context.original_pool
            raw, fused = context.raw_evidence, context.fused_evidence
            with torch.no_grad():
                head.projection[-1].weight.copy_(torch.linspace(-10., 10., 32)[None])
            model()
            self.assertFalse(torch.equal(original['selected_local'], context.pool['selected_local']))
            for key in ('logits', 'base_logits', 'boxes', 'memory', 'coarse_unact'):
                self.assertTrue(torch.equal(original[key], context.pool[key]), key)
            self.assertTrue(torch.equal(raw, context.raw_evidence))
            self.assertTrue(torch.equal(fused, context.fused_evidence))
            self.assertTrue(torch.equal(original['logits'].argmax(-1), context.pool['logits'].argmax(-1)))
            torch.testing.assert_close(context.live_scores, context.pool['selection_scores'], rtol=0, atol=1e-6)
            torch.testing.assert_close(context.proxy_logits.amax(-1), context.live_scores, rtol=0, atol=1e-6)
            task_gradient = torch.autograd.grad(tuple_task(context), context.live_scores)[0]
            self.assertTrue(torch.equal(task_gradient, torch.zeros_like(task_gradient)))

    def test_empty_pair_task_graph_reaches_every_head_parameter_with_zero_gradient(self):
        from tools.c_independent_selection_gradient import (
            install_independent_selection_head, IndependentSelectionGradientContext,
        )
        torch.manual_seed(5)
        model = TinyPoolDetector().requires_grad_(False)
        model.frontend.pool_size = 300
        head = install_independent_selection_head(model)
        with IndependentSelectionGradientContext(model, head, enabled=True) as context:
            model()
            self.assertEqual(context.pairs['batch_indices'].numel(), 0)
            tuple_task(context).backward()
            for parameter in head.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.equal(parameter.grad, torch.zeros_like(parameter.grad)))


if __name__ == '__main__':
    unittest.main()
