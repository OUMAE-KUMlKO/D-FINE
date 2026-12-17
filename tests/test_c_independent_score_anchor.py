import unittest

import torch

import test_c_native_score_anchor as fixture
from tools.train_boundary_query import criterion_inputs


class CIndependentScoreAnchorTest(unittest.TestCase):
    def setUp(self):
        fixture.CNativeScoreAnchorTest.setUp(self)
        # A real C/matcher fixture with a different assignment for the second GT.
        with torch.no_grad():
            self.model.frontend.delta_projection.weight.mul_(10)
        # Exercise the non-None values path so C IoUs cannot leak into base labels.
        self.criterion.boxes_weight_format = 'iou'

    def test_zero_weight_preserves_full_loss_and_gradients(self):
        from tools.c_independent_score_anchor import CIndependentScoreAnchor
        parameters = list(self.model.parameters())
        original = self.criterion(criterion_inputs(self.model()), self.targets)
        original_gradients = torch.autograd.grad(sum(original.values()), parameters)
        with CIndependentScoreAnchor(self.model, self.criterion, weight=0) as anchor:
            current = self.criterion(criterion_inputs(self.model()), self.targets)
            gradients = torch.autograd.grad(sum(current.values()), parameters)
            self.assertEqual(anchor.last_stats['matching'], 'independent_pool_hungarian')
        self.assertEqual(original.keys(), current.keys())
        for key in original:
            self.assertTrue(torch.equal(original[key], current[key]), key)
        for before, after in zip(original_gradients, gradients):
            self.assertTrue(torch.equal(before, after))

    def test_independent_labels_change_only_encoder_vfl_and_recompute_iou(self):
        from tools.c_independent_score_anchor import CIndependentScoreAnchor
        native = self.criterion(criterion_inputs(self.model()), self.targets)
        method = self.criterion.loss_labels_vfl
        calls = []
        handle = self.criterion.matcher.register_forward_hook(lambda *args: calls.append(1))
        try:
            with CIndependentScoreAnchor(self.model, self.criterion, weight=.5) as anchor:
                outputs = criterion_inputs(self.model())
                base = self.model.last_pool['base_logits']
                actual = self.criterion(outputs, self.targets)
                self.assertEqual(len(calls), 5)  # Original final/aux/pre/encoder, plus base only.
                encoder = outputs['enc_aux_outputs'][0]
                raw_outputs = dict(encoder, pred_logits=base.float())
                corrected_indices = self.criterion.matcher(encoder, self.targets)['indices']
                own_indices = self.criterion.matcher(raw_outputs, self.targets)['indices']
                self.assertFalse(torch.equal(corrected_indices[0][0], own_indices[0][0]))
                self.assertLess(anchor.last_stats['same_gt_candidate'], anchor.last_stats['common_matched_gt'])
                corrected_values = self.criterion.get_loss_meta_info('vfl', encoder,
                    self.targets, corrected_indices)['values']
                corrected = method(encoder, self.targets, corrected_indices, 2,
                                   values=corrected_values)['loss_vfl']
                own = method(raw_outputs, self.targets, own_indices, 2, values=None)['loss_vfl']
                shared = method(raw_outputs, self.targets, corrected_indices, 2,
                                values=corrected_values)['loss_vfl']
                leaked_iou = method(raw_outputs, self.targets, own_indices, 2,
                                    values=corrected_values)['loss_vfl']
                self.assertFalse(torch.equal(own, shared))
                self.assertFalse(torch.equal(own, leaked_iou))
                expected = (.5 * corrected + .5 * own) * self.criterion.weight_dict['loss_vfl']
                self.assertTrue(torch.equal(actual['loss_vfl_enc_0'], expected))
                actual_gradient = torch.autograd.grad(actual['loss_vfl_enc_0'], base, retain_graph=True)[0]
                expected_gradient = torch.autograd.grad(expected, base)[0]
                self.assertTrue(torch.equal(actual_gradient, expected_gradient))
                self.assertEqual(anchor.last_stats['encoder_calls'], 1)
        finally:
            handle.remove()
        for key in native:
            if key != 'loss_vfl_enc_0':
                self.assertTrue(torch.equal(native[key], actual[key]), key)

    def test_exception_restores_methods_hooks_and_model_state_schema(self):
        from tools.c_independent_score_anchor import CIndependentScoreAnchor
        method, matcher = self.criterion.loss_labels_vfl, self.criterion.matcher
        keys = set(self.model.state_dict())
        hooks = (len(self.model.frontend._forward_hooks), len(self.criterion._forward_pre_hooks),
                 len(self.criterion._forward_hooks))
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with CIndependentScoreAnchor(self.model, self.criterion, weight=.5):
                self.model()
                raise RuntimeError('intentional')
        self.assertEqual(self.criterion.loss_labels_vfl, method)
        self.assertIs(self.criterion.matcher, matcher)
        self.assertEqual(set(self.model.state_dict()), keys)
        self.assertEqual(hooks, (len(self.model.frontend._forward_hooks),
            len(self.criterion._forward_pre_hooks), len(self.criterion._forward_hooks)))


if __name__ == '__main__':
    unittest.main()
