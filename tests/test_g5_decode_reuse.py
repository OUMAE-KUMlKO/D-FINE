"""Exact CPU checks for reusing G5's already decoded ordinary-query boxes."""

from contextlib import ExitStack, contextmanager
import importlib
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from test_all_layer_strip import make_model
from test_gt_refinement import normalized_targets
from tools.g5_cache_diagnostic import G5CacheDiagnostic
from tools.g5_scalar_validation_cache import G5ScalarValidationCache
from tools.g5_wide_band import WideBandEvidence
from tools.shared_g5_inference_fastpath import SharedG5InferenceFastpath


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def observe_layers(model):
    rows = {'boxes': [], 'corners': [], 'masks': []}
    original = model.decoder.decoder.forward

    def observe(event, payload):
        if event == 'layer_boxes':
            rows['boxes'].append(payload['boxes'].detach().clone())

    def forward(*args, **kwargs):
        kwargs['first_sampling_observer'] = observe
        return original(*args, **kwargs)

    handles = [model.refiner.register_forward_hook(
        lambda module, args, output: rows['corners'].append(output.detach().clone()))]
    handles.extend(head.register_forward_hook(
        lambda module, args, output: rows['masks'].append(output['refinement_mask'].clone()))
        for head in model.refiner.heads)
    try:
        with patch.object(model.decoder.decoder, 'forward', forward):
            yield rows
    finally:
        for handle in handles:
            handle.remove()


class DecodeReuseTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT / 'tools/g5_decode_reuse.py').is_file(),
                        'G5 decoded-box reuse is not implemented')
        self.Reuse = importlib.import_module('tools.g5_decode_reuse').G5DecodeReuse
        self.stamp = importlib.import_module('tools.g5_decode_reuse').restoration_stamp
        torch.manual_seed(71)
        self.model = make_model(checkpoint_strips=False, use_log_prior=False).eval()
        with torch.no_grad():
            for head in self.model.refiner.heads:
                head.score_head[-1].weight.normal_(std=0.03)
        self.images = torch.randn(1, 3, 16, 24)

    def equal(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    def test_six_layers_exact_for_valid_mixed_invalid_and_nonfinite_zero(self):
        for case in ('valid', 'mixed', 'invalid', 'nonfinite_zero'):
            with self.subTest(case=case), ExitStack() as stack, torch.no_grad():
                if case in ('mixed', 'invalid'):
                    def invalidate(module, args):
                        feature, query, *rest = args
                        query = query.clone()
                        query[:, 1 if case == 'mixed' else slice(None)] = float('nan')
                        return (feature, query, *rest)
                    for head in self.model.refiner.heads:
                        handle = head.register_forward_pre_hook(invalidate)
                        stack.callback(handle.remove)
                if case == 'nonfinite_zero':
                    for head in self.model.refiner.heads:
                        head.query_projection.bias[0] = float('inf')
                with observe_layers(self.model) as expected_layers:
                    expected = self.model(self.images)
                with self.Reuse(self.model) as reuse, observe_layers(self.model) as actual_layers:
                    actual = self.model(self.images)
                    second = self.model(self.images)
                self.equal(actual, expected)
                self.equal(second, expected)
                self.equal({k: v[:6] for k, v in actual_layers.items()}, expected_layers)
                self.assertEqual(len(expected_layers['boxes']), 6)
                if case == 'mixed':
                    self.assertTrue(all(mask.tolist() == [[True, False, True]]
                                        for mask in expected_layers['masks']))
                if case in ('invalid', 'nonfinite_zero'):
                    self.assertTrue(all(not mask.any() for mask in expected_layers['masks']))
                    self.assertTrue(torch.isfinite(actual['pred_boxes']).all())
                report = reuse.report()
                self.assertEqual(report['forwards'], 2)
                for row in report['layers']:
                    self.assertEqual(row, dict(pre_decodes=2, head_decodes=2,
                                              post_decodes_skipped=2, bypasses=0))

    def test_existing_context_stack_and_restoration(self):
        stamp = self.stamp(self.model)
        original = (self.model.forward, self.model.refiner.forward,
                    self.model.decoder.integral.forward)
        with WideBandEvidence(self.model, 1, image_size=(16, 24)), \
                G5CacheDiagnostic(self.model, 'shared_evidence'), \
                SharedG5InferenceFastpath(self.model), G5ScalarValidationCache(self.model):
            outer_forward = self.model.forward
            with torch.inference_mode():
                expected = self.model(self.images)
            with self.Reuse(self.model) as reuse, torch.inference_mode():
                self.equal(self.model(self.images), expected)
            self.assertIs(self.model.forward, outer_forward)
            self.assertEqual(sum(row['post_decodes_skipped'] for row in reuse.report()['layers']), 6)
        self.assertEqual((self.model.forward, self.model.refiner.forward,
                          self.model.decoder.integral.forward), original)
        for module in (self.model, self.model.refiner, self.model.decoder.integral):
            self.assertNotIn('forward', vars(module))
        self.assertEqual(self.stamp(self.model), stamp)

    def test_training_gradients_dn_and_aux_outputs_are_unchanged(self):
        self.model.train()
        targets = normalized_targets()

        def run():
            self.model.zero_grad(set_to_none=True)
            torch.manual_seed(85)
            result = self.model(self.images, targets)
            (result['pred_boxes'].sum() + result['pred_logits'].sum()).backward()
            gradients = {name: parameter.grad.clone() for name, parameter in
                         self.model.named_parameters() if parameter.grad is not None}
            return result, gradients

        expected = run()
        with self.Reuse(self.model) as reuse:
            actual = run()
        self.equal(actual, expected)
        self.assertEqual(len(actual[0]['aux_outputs']), 5)
        self.assertIn('dn_outputs', actual[0])
        self.assertEqual(sum(row['post_decodes_skipped'] for row in reuse.report()['layers']), 0)
        self.assertEqual(sum(row['bypasses'] for row in reuse.report()['layers']), 6)

    def test_eval_grad_and_training_no_grad_bypass(self):
        self.model.decoder.num_denoising = 0
        for training in (False, True):
            self.model.train(training)
            with torch.set_grad_enabled(not training):
                expected = self.model(self.images)
                with self.Reuse(self.model) as reuse:
                    self.equal(self.model(self.images), expected)
            self.assertEqual(sum(row['post_decodes_skipped'] for row in reuse.report()['layers']), 0)

    def test_deferred_consumer_mismatch_recomputes_real_distances(self):
        module = importlib.import_module(type(self.model.decoder.decoder).__module__)
        original_integral = self.model.decoder.integral.forward
        with self.Reuse(self.model) as reuse, torch.no_grad():
            reused_decode = module.distance2bbox

            def different_refs(refs, distances, scale):
                return reused_decode(refs if isinstance(distances, torch.Tensor)
                                      else refs.clone(), distances, scale)

            with patch.object(module, 'distance2bbox', different_refs):
                actual = self.model(self.images)
        with torch.no_grad():
            expected = self.model(self.images)
        self.equal(actual, expected)
        self.assertEqual(self.model.decoder.integral.forward, original_integral)
        for row in reuse.report()['layers']:
            # Only the deferred consumer gets cloned refs. Its safe fallback
            # must materialize the original Integral result before decoding.
            self.assertEqual(row['pre_decodes'], 1)
            self.assertEqual(row['head_decodes'], 1)
            self.assertEqual(row['post_decodes_skipped'], 0)
            self.assertEqual(row['bypasses'], 1)

    def test_eval_dn_deployed_project_and_autocast_bypass(self):
        original = self.model.decoder.decoder.forward

        def denoising(*args, **kwargs):
            kwargs['dn_meta'] = {'dn_num_split': [1, 2]}
            return original(*args, **kwargs)

        with patch.object(self.model.decoder.decoder, 'forward', denoising), torch.no_grad():
            expected = self.model(self.images)
            with self.Reuse(self.model) as reuse:
                self.equal(self.model(self.images), expected)
            self.assertEqual(sum(row['post_decodes_skipped'] for row in reuse.report()['layers']), 0)
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            expected = self.model(self.images)
            with self.Reuse(self.model) as reuse:
                self.equal(self.model(self.images), expected)
            self.assertEqual(sum(row['post_decodes_skipped'] for row in reuse.report()['layers']), 0)
        self.model.decoder.decoder.convert_to_deploy()
        with torch.no_grad():
            expected = self.model(self.images)
            with self.Reuse(self.model) as reuse:
                self.equal(self.model(self.images), expected)
            self.assertEqual(sum(row['post_decodes_skipped'] for row in reuse.report()['layers']), 0)

    def test_exception_clears_state_and_context_restores(self):
        stamp = self.stamp(self.model)
        originals = (self.model.forward, self.model.refiner.forward,
                     self.model.decoder.integral.forward)

        def fail(module, args):
            raise RuntimeError('deliberate failure')

        with self.Reuse(self.model) as reuse, torch.no_grad():
            hook = self.model.refiner.heads[1].register_forward_pre_hook(fail)
            try:
                with self.assertRaisesRegex(RuntimeError, 'deliberate failure'):
                    self.model(self.images)
            finally:
                hook.remove()
            self.assertIsNone(reuse._pending)
            self.assertIsNone(reuse._active_refiner)
            actual = self.model(self.images)
        with torch.no_grad():
            self.equal(actual, self.model(self.images))
        self.assertEqual((self.model.forward, self.model.refiner.forward,
                          self.model.decoder.integral.forward), originals)
        self.assertEqual(self.stamp(self.model), stamp)


if __name__ == '__main__':
    unittest.main()
