import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector
from src.zoo.dfine.dfine_criterion import DFINECriterion
from src.zoo.dfine.matcher import HungarianMatcher


class SelectionGradientProbeTest(unittest.TestCase):
    def test_gt_free_cutoff_pair_ties_and_real_topk_exchange(self):
        from tools.c_selection_gradient_probe import plan_cutoff_probe
        logits = torch.full((2, 304, 2), -10.)
        logits[:, :, 0] = torch.arange(304, 0, -1)/100
        logits[1, 299] = torch.tensor([-10., .05])
        boxes = torch.tensor([.1, .1, .05, .05]).repeat(2, 304, 1)
        boxes[:, [299, 300, 302]] = torch.tensor([.5, .5, .2, .2])
        pool = dict(logits=logits, boxes=boxes, selected_local=torch.arange(300).repeat(2, 1))
        override, pairs = plan_cutoff_probe(pool)
        self.assertEqual(pairs['batch_indices'].tolist(), [0])
        self.assertEqual(pairs['probe_slots'].tolist(), [299])
        self.assertEqual(pairs['out_pool_indices'].tolist(), [299])
        self.assertEqual(pairs['in_pool_indices'].tolist(), [300])
        self.assertEqual(float(pairs['pair_iou'][0]), 1.)
        scores = logits[0].amax(-1).clone()
        scores[300] = (scores[298]+scores[299])/2
        self.assertTrue(torch.equal(override[0], scores.argsort(descending=True, stable=True)[:300]))
        self.assertTrue(torch.equal(override[1], pool['selected_local'][1]))
        again, repeated = plan_cutoff_probe(pool)
        self.assertTrue(torch.equal(again, override))
        for key in pairs:
            self.assertTrue(torch.equal(repeated[key], pairs[key]))
        pool['selected_local'][0, :2] = torch.tensor([1, 0])
        with self.assertRaisesRegex(ValueError, 'Top'):
            plan_cutoff_probe(pool)

    def test_bridge_all_tuple_identity_and_only_score_gradient(self):
        from tools.c_selection_gradient_probe import SelectionGradientProbeContext
        torch.manual_seed(5)
        model = TinyPoolDetector().requires_grad_(False)
        observed = []
        observer = model.frontend.register_forward_hook(
            lambda _module, _args, output: observed.append(output['pool']['selected_boundary_evidence']))
        with SelectionGradientProbeContext(model) as context:
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                original = model()
                original_pool = context.original_pool
                context.mode = 'bridge'
                current = model()
                self.assertEqual(sampling.call_count, 2)
            self.assertEqual(context.score_leaves.shape, (1, 2))
            self.assertTrue(context.score_leaves.is_leaf)
            self.assertTrue(torch.equal(context.alpha, torch.zeros_like(context.alpha)))
            for key in ('pred_logits', 'pred_boxes'):
                self.assertTrue(torch.equal(original[key], current[key]), key)
            for key, value in original_pool.items():
                self.assertTrue(torch.equal(value, context.pool[key]), key)
                self.assertFalse(context.original_pool[key].requires_grad, key)
            for key in ('content', 'boxes_unact'):
                self.assertTrue(torch.equal(context.output[key], context.original_output[key]), key)
            self.assertTrue(torch.equal(observed[-1], context.pool['selected_boundary_evidence']))
            loss = (2*context.output['content'].sum()+3*context.output['boxes_unact'].sum()
                    +5*context.pool['selected_boundary_evidence'].sum())
            paths = ('content', 'reference', 'evidence')
            gradients = torch.autograd.grad(loss, [context.score_leaves, context.alpha]
                +[context.branch_alphas[key] for key in paths])
            expected_paths = [coefficient*context.directions[key].flatten(1).sum(-1)
                              for coefficient,key in zip((2, 3, 5), paths)]
            expected = sum(expected_paths)
            torch.testing.assert_close(gradients[1], expected)
            for actual, target in zip(gradients[2:], expected_paths):
                torch.testing.assert_close(actual, target)
            p = torch.sigmoid(context.score_leaves.detach()[:, 1]-context.score_leaves.detach()[:, 0])
            expected_scores = torch.stack((-expected*p*(1-p), expected*p*(1-p)), -1)
            torch.testing.assert_close(gradients[0], expected_scores)
            for parameter in model.parameters():
                self.assertIsNone(parameter.grad)
        observer.remove()
        self.assertEqual(len(model.frontend._forward_hooks), 0)
        self.assertEqual(len(model.frontend._forward_pre_hooks), 0)

    def test_numeric_endpoint_matches_complete_existing_swap(self):
        from tools.c_selection_gradient_probe import SelectionGradientProbeContext
        from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext
        torch.manual_seed(5)
        model = TinyPoolDetector().requires_grad_(False)
        with SelectionGradientProbeContext(model) as context, torch.no_grad():
            context.mode = 'numeric'
            context.numeric_alpha = 0.
            model()
            self.assertIsNone(context.score_leaves)
            for key in ('content', 'boxes_unact'):
                self.assertTrue(torch.equal(context.output[key], context.original_output[key]))
            context.numeric_alpha = 1.
            model()
            override = context.selected_override.clone()
            content, references = context.output['content'], context.output['boxes_unact']
            evidence = context.pool['selected_boundary_evidence']
            original_ids = context.pool['selected_local'].clone()
            self.assertTrue(torch.equal(original_ids, context.original_pool['selected_local']))
            self.assertFalse(torch.equal(original_ids, override))
            self.assertFalse(content.requires_grad)
            self.assertFalse(references.requires_grad)
        with QualifiedSwapContext(model) as actual, torch.no_grad():
            actual.selected_override = override
            model()
            self.assertTrue(torch.equal(content, actual.output['content']))
            self.assertTrue(torch.equal(references, actual.output['boxes_unact']))
            self.assertTrue(torch.equal(evidence, actual.pool['selected_boundary_evidence']))

    def test_fixed_final_three_losses_match_native_and_freeze_vfl_targets(self):
        from tools.c_selection_gradient_probe import (
            prepare_fixed_final_loss, fixed_final_loss, dynamic_final_loss,
        )
        torch.manual_seed(3)
        criterion = DFINECriterion(
            HungarianMatcher(dict(cost_class=2, cost_bbox=5, cost_giou=2), use_focal_loss=True),
            weight_dict=dict(loss_vfl=1., loss_bbox=5., loss_giou=2.),
            losses=['vfl', 'boxes'], alpha=.75, gamma=2., num_classes=3)
        output = dict(pred_logits=torch.randn(1, 4, 3, requires_grad=True),
            pred_boxes=torch.tensor([[[.5, .5, .22, .18], [.2, .2, .11, .12],
                                      [.7, .7, .3, .2], [.4, .4, .1, .1]]], requires_grad=True))
        targets = [dict(labels=torch.tensor([0, 2]),
                        boxes=torch.tensor([[.5, .5, .2, .2], [.2, .2, .1, .1]]))]
        native, indices = dynamic_final_loss(output, targets, criterion, 2)
        fixed = prepare_fixed_final_loss(output, targets, indices, 2)
        losses = fixed_final_loss(output, fixed)
        for key in native:
            torch.testing.assert_close(losses[key], native[key], atol=1e-7, rtol=1e-6)
        actual_gradients = torch.autograd.grad(losses['total'], list(output.values()), retain_graph=True)
        native_gradients = torch.autograd.grad(native['total'], list(output.values()))
        for actual, expected in zip(actual_gradients, native_gradients):
            torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
        changed = dict(output, pred_logits=(output['pred_logits'].detach()+.3).requires_grad_())
        altered = fixed_final_loss(changed, fixed)
        expected = (F.binary_cross_entropy_with_logits(changed['pred_logits'], fixed['target_score'],
                    reduction='none')*fixed['vfl_weight']).mean(1).sum()*4/2
        torch.testing.assert_close(altered['loss_vfl'], expected)
        vfl_gradient = torch.autograd.grad(altered['loss_vfl'], changed['pred_logits'])[0]
        torch.testing.assert_close(vfl_gradient,
            fixed['vfl_weight']*(changed['pred_logits'].detach().sigmoid()-fixed['target_score'])/2)
        for key in ('target_score', 'vfl_weight', 'target_boxes', 'num_boxes'):
            self.assertFalse(fixed[key].requires_grad)


if __name__ == '__main__':
    unittest.main()
