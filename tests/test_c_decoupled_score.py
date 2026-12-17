import unittest
from types import SimpleNamespace

import torch

from src.zoo.dfine.dfine_criterion import DFINECriterion
from src.zoo.dfine.matcher import HungarianMatcher
from test_c_final_quality import TinyQualityDetector, cast_for_criterion


SCORE_PREFIXES = ('frontend.boundary_encoder.', 'frontend.fusion.',
                  'frontend.delta_projection.')


class CDecoupledScoreTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = TinyQualityDetector()
        self.criterion = DFINECriterion(
            HungarianMatcher(dict(cost_class=2, cost_bbox=5, cost_giou=2), use_focal_loss=True),
            weight_dict=dict(loss_vfl=1.3, loss_bbox=5, loss_giou=2),
            losses=['vfl', 'boxes'], alpha=.75, num_classes=3)
        self.targets = [dict(labels=torch.tensor([0, 2]),
            boxes=torch.tensor([[.25, .3, .2, .15], [.65, .7, .1, .2]]))]

    def context(self, weight, model=None):
        from tools.c_decoupled_score import CDecoupledScoreContext
        return CDecoupledScoreContext(model or self.model, self.criterion, weight=weight)

    def test_control_preserves_all_losses_and_gradients_exactly(self):
        parameters = tuple(self.model.parameters())
        original = self.criterion(cast_for_criterion(self.model()), self.targets)
        original_grad = torch.autograd.grad(sum(original.values()), parameters)
        with self.context(0) as context:
            actual = self.criterion(cast_for_criterion(self.model()), self.targets)
            actual_grad = torch.autograd.grad(sum(actual.values()), parameters)
            self.assertEqual(context.report()['encoder_calls'], 1)
        self.assertEqual(original.keys(), actual.keys())
        for key in original:
            self.assertTrue(torch.equal(original[key], actual[key]), key)
        for a, b in zip(original_grad, actual_grad):
            self.assertTrue(torch.equal(a, b))

    def test_decoupling_changes_only_pool_vfl_and_reuses_matching(self):
        original = self.criterion(cast_for_criterion(self.model()), self.targets)
        calls = []
        handle = self.criterion.matcher.register_forward_hook(lambda *args: calls.append(1))
        try:
            with self.context(1) as context:
                actual = self.criterion(cast_for_criterion(self.model()), self.targets)
                self.assertEqual(len(calls), 4)
                self.assertEqual(context.last_stats['encoder_calls'], 1)
                self.assertEqual(context.report()['criterion_calls'], 1)
                expected = (context.last_native + context.last_isolated) * 1.3
                torch.testing.assert_close(actual['loss_vfl_enc_0'], expected, rtol=0, atol=0)
                torch.testing.assert_close(context.last_isolated, context.last_original_corrected,
                                           rtol=0, atol=0)
                self.assertEqual(context.last_stats['mixed_vfl'],
                                 float((context.last_native + context.last_isolated).detach()))
                self.assertNotEqual(float(actual['loss_vfl_enc_0']), float(original['loss_vfl_enc_0']))
        finally:
            handle.remove()
        self.assertEqual(original.keys(), actual.keys())
        for key in original:
            if key != 'loss_vfl_enc_0':
                self.assertTrue(torch.equal(original[key], actual[key]), key)

    def test_isolated_gradients_equal_original_c_only_and_native_avoids_c(self):
        # Exercise the requested fixture.score fallback without changing the actual detector.
        fixture = SimpleNamespace(frontend=self.model.frontend, score=self.model.decoder.enc_score_head)
        names, parameters = zip(*self.model.named_parameters())
        with self.context(1, fixture) as context:
            output = cast_for_criterion(self.model())
            self.criterion(output, self.targets)
            isolated = torch.autograd.grad(context.last_isolated, parameters,
                retain_graph=True, allow_unused=True)
            corrected = torch.autograd.grad(context.last_original_corrected, parameters,
                retain_graph=True, allow_unused=True)
            native = torch.autograd.grad(context.last_native, parameters,
                retain_graph=True, allow_unused=True)
            for name, new, old, base in zip(names, isolated, corrected, native):
                if name.startswith(SCORE_PREFIXES):
                    self.assertIsNotNone(new, name)
                    self.assertGreater(float(new.norm()), 0, name)
                    torch.testing.assert_close(new, old, rtol=0, atol=0, msg=name)
                    self.assertIsNone(base, name)
                else:
                    self.assertIsNone(new, name)
            outside = (self.model.last_pool['base_logits'], self.model.last_pool['boxes'],
                       output['pred_logits'], output['pred_boxes'])
            self.assertTrue(all(g is None for g in torch.autograd.grad(
                context.last_isolated, outside, retain_graph=True, allow_unused=True)))
            self.assertGreater(float(native[names.index('decoder.enc_score_head.weight')].norm()), 0)
            self.assertGreater(float(native[names.index('memory')].norm()), 0)

    def test_live_evidence_restores_original_boundary_gradients_only(self):
        from tools.c_decoupled_score import CDecoupledScoreContext
        names, parameters = zip(*self.model.named_parameters())
        with CDecoupledScoreContext(self.model, self.criterion, weight=1,
                                   detach_evidence=False) as context:
            output = cast_for_criterion(self.model())
            self.criterion(output, self.targets)
            self.assertFalse(context.last_stats['evidence_detached'])
            isolated = torch.autograd.grad(context.last_isolated, parameters,
                retain_graph=True, allow_unused=True)
            corrected = torch.autograd.grad(context.last_original_corrected, parameters,
                retain_graph=True, allow_unused=True)
            native = torch.autograd.grad(context.last_native, parameters,
                retain_graph=True, allow_unused=True)
            for name, new, old, base in zip(names, isolated, corrected, native):
                allowed = (name.startswith(SCORE_PREFIXES + ('frontend.projection.',))
                           or name == 'feature')
                if allowed:
                    self.assertIsNotNone(new, name)
                    self.assertGreater(float(new.norm()), 0, name)
                    torch.testing.assert_close(new, old, rtol=0, atol=0, msg=name)
                    self.assertIsNone(base, name)
                else:
                    self.assertIsNone(new, name)
            outside = (self.model.last_pool['base_logits'], self.model.last_pool['boxes'],
                       output['pred_logits'], output['pred_boxes'])
            self.assertTrue(all(g is None for g in torch.autograd.grad(
                context.last_isolated, outside, retain_graph=True, allow_unused=True)))
            self.assertGreater(float(native[names.index('decoder.enc_score_head.weight')].norm()), 0)
            self.assertGreater(float(native[names.index('memory')].norm()), 0)

    def test_empty_gt_reentry_and_exception_restore_hooks_and_state(self):
        empty = [dict(labels=torch.empty(0, dtype=torch.long), boxes=torch.empty(0, 4))]
        original_method = self.criterion.loss_labels_vfl
        state_keys = set(self.model.state_dict())
        def hook_counts():
            return (len(self.model.frontend.boundary_encoder._forward_pre_hooks),
                    len(self.model.frontend._forward_hooks),
                    len(self.criterion._forward_pre_hooks), len(self.criterion._forward_hooks))
        before = hook_counts()
        with self.context(1) as context:
            output = cast_for_criterion(self.model())
            losses = self.criterion(output, empty)
            self.assertTrue(all(bool(torch.isfinite(v)) for v in losses.values()))
            self.assertEqual(context.report()['encoder_calls'], 1)
            with self.assertRaisesRegex(RuntimeError, 'frontend'):
                self.criterion(output, empty)
            self.criterion(cast_for_criterion(self.model()), empty)
            self.assertEqual(context.report()['encoder_calls'], 2)
        self.assertEqual(self.criterion.loss_labels_vfl, original_method)
        self.assertEqual(hook_counts(), before)
        self.assertEqual(set(self.model.state_dict()), state_keys)
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with self.context(1):
                self.model()
                raise RuntimeError('intentional')
        self.assertEqual(self.criterion.loss_labels_vfl, original_method)
        self.assertEqual(hook_counts(), before)
        self.assertNotIn('loss_labels_vfl', vars(self.criterion))


if __name__ == '__main__':
    unittest.main()
