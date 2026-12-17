import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector
from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd
from src.zoo.dfine.dfine_criterion import DFINECriterion


def trainable_scorer(model):
    from tools.c_local_selection_gradient import CScoreMLP
    model.requires_grad_(False)
    scorer = CScoreMLP(model.frontend).requires_grad_(True)
    return scorer


def tuple_task(context):
    return (context.output['content'].square().sum()
            +context.output['boxes_unact'].square().sum()
            +context.pool['selected_boundary_evidence'].square().sum())


class LocalSelectionGradientTest(unittest.TestCase):
    def test_only_intersecting_cutoff_pairs_survive(self):
        from tools.c_local_selection_gradient import plan_local_cutoff_probe
        logits = torch.full((2, 302, 2), -10.)
        logits[:, :, 0] = torch.arange(302, 0, -1)/100
        boxes = torch.tensor([.1, .1, .05, .05]).repeat(2, 302, 1)
        boxes[:, 299] = torch.tensor([.7, .7, .1, .1])
        boxes[0, 301] = boxes[0, 299]
        pool = dict(logits=logits, boxes=boxes, selected_local=torch.arange(300).repeat(2, 1))
        override, pairs = plan_local_cutoff_probe(pool)
        self.assertEqual(pairs['batch_indices'].tolist(), [0])
        self.assertEqual(pairs['in_pool_indices'].tolist(), [301])
        self.assertEqual(pairs['probe_slots'].tolist(), [299])
        self.assertGreater(float(pairs['pair_iou'].min()), 0.)
        self.assertTrue(torch.equal(override[1], pool['selected_local'][1]))

    def test_hard_forward_is_identical_and_shadow_adds_no_sampling_or_state(self):
        from tools.c_local_selection_gradient import CScoreMLP, LocalSelectionGradientContext
        full = CScoreMLP(BoundaryScoreFrontEnd(hidden_dim=256, num_classes=10, evidence_dim=32))
        self.assertEqual(sum(parameter.numel() for parameter in full.parameters()), 20832)
        torch.manual_seed(5)
        model = TinyPoolDetector()
        scorer = trainable_scorer(model)
        state_keys = set(model.state_dict())
        with LocalSelectionGradientContext(model, scorer, enabled=False) as context:
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                before = model()
                before_output, before_pool = context.output, context.pool
                raw = context.raw_evidence
                context.enabled = True
                after = model()
                self.assertEqual(sampling.call_count, 2)
            self.assertEqual(len(context.pairs['batch_indices']), 1)
            self.assertEqual(context.shadow_max_abs_error, 0.)
            self.assertTrue(torch.equal(context.raw_evidence, raw))
            self.assertTrue(all(not value.requires_grad for value in context.inputs()))
            self.assertTrue(torch.equal(context.live_logits.detach(), context.original_pool['logits']))
            for key in ('pred_logits', 'pred_boxes'):
                self.assertTrue(torch.equal(before[key], after[key]), key)
            for key in ('content', 'boxes_unact'):
                self.assertTrue(torch.equal(before_output[key], context.output[key]), key)
            for key, value in before_pool.items():
                self.assertTrue(torch.equal(value, context.pool[key]), key)
                self.assertFalse(context.original_pool[key].requires_grad, key)
        self.assertEqual(set(model.state_dict()), state_keys)
        self.assertEqual(len(model.frontend._forward_hooks), 0)
        self.assertEqual(len(model.frontend.boundary_encoder._forward_pre_hooks), 0)

    def test_bridge_task_gradient_reaches_only_original_c_score_modules(self):
        from tools.c_local_selection_gradient import LocalSelectionGradientContext
        torch.manual_seed(5)
        model = TinyPoolDetector()
        scorer = trainable_scorer(model)
        scorer_ids = {id(parameter) for parameter in scorer.parameters()}
        with LocalSelectionGradientContext(model, scorer, enabled=True) as context:
            model()
            task = tuple_task(context)
            signal = torch.autograd.grad(task, context.live_logits, retain_graph=True)[0]
            self.assertGreater(float(signal.abs().sum()), 0.)
            expected_mask = torch.zeros_like(signal, dtype=torch.bool)
            batch = context.pairs['batch_indices']
            for key in ('out_pool_indices', 'in_pool_indices'):
                candidates = context.pairs[key]
                labels = context.live_logits.detach()[batch, candidates].argmax(-1)
                expected_mask[batch, candidates, labels] = True
            self.assertTrue(torch.equal(signal[~expected_mask], torch.zeros_like(signal[~expected_mask])))
            task.backward()
            for parameter in scorer.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
            self.assertGreater(sum(float(parameter.grad.abs().sum()) for parameter in scorer.parameters()), 0.)
            for parameter in model.parameters():
                if id(parameter) not in scorer_ids:
                    self.assertIsNone(parameter.grad)

    def test_control_pool_loss_and_gradients_equal_native_vfl(self):
        from tools.c_local_selection_gradient import LocalSelectionGradientContext
        torch.manual_seed(5)
        model = TinyPoolDetector()
        scorer = trainable_scorer(model)
        criterion = DFINECriterion(matcher=None, weight_dict={'loss_vfl': 1.},
                                   losses=['vfl'], alpha=.75, gamma=2., num_classes=3)
        targets = [dict(boxes=torch.tensor([[.4, .4, .2, .2]]), labels=torch.tensor([0]))]
        indices = [(torch.tensor([2]), torch.tensor([0]))]
        with LocalSelectionGradientContext(model, scorer, enabled=False) as context:
            model()
            actual = context.original_output['pool']
            old_loss = criterion.loss_labels_vfl(
                dict(pred_logits=actual['logits'], pred_boxes=actual['boxes']), targets, indices, 1)['loss_vfl']
            new_loss = criterion.loss_labels_vfl(
                dict(pred_logits=context.live_logits, pred_boxes=context.pool['boxes']), targets, indices, 1)['loss_vfl']
            self.assertTrue(torch.equal(old_loss, new_loss))
            parameters = list(scorer.parameters())
            old_gradients = torch.autograd.grad(old_loss, parameters)
            new_gradients = torch.autograd.grad(new_loss, parameters, retain_graph=True)
            for old, new in zip(old_gradients, new_gradients):
                self.assertTrue(torch.equal(old, new))
            task_gradient = torch.autograd.grad(tuple_task(context), context.live_logits)[0]
            self.assertTrue(torch.equal(task_gradient, torch.zeros_like(task_gradient)))

    def test_no_pair_keeps_all_scorer_parameters_in_zero_task_graph(self):
        from tools.c_local_selection_gradient import LocalSelectionGradientContext
        torch.manual_seed(5)
        model = TinyPoolDetector()
        model.frontend.pool_size = 300
        scorer = trainable_scorer(model)
        with LocalSelectionGradientContext(model, scorer, enabled=True) as context:
            model()
            self.assertEqual(context.pairs['batch_indices'].numel(), 0)
            self.assertTrue(context.zero.requires_grad)
            tuple_task(context).backward()
            for parameter in scorer.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.equal(parameter.grad, torch.zeros_like(parameter.grad)))


if __name__ == '__main__':
    unittest.main()
