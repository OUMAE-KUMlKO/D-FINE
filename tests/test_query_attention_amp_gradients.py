"""AMP diagnostic gradients must be scaled before half-precision backward edges."""
from types import SimpleNamespace
import unittest

import torch

from tools import probe_query_attention as probe


class AttentionAMPGradientTests(unittest.TestCase):
    def scaler(self, scale):
        return SimpleNamespace(scale=lambda loss: loss * scale, get_scale=lambda: scale)

    def test_half_backward_underflow_is_avoided_before_fp32_unscale(self):
        evidence = torch.tensor([1.], dtype=torch.float16, requires_grad=True)
        loss = evidence.float().sum() * 1e-8
        raw = torch.autograd.grad(loss, evidence, retain_graph=True)[0]
        scaled = torch.autograd.grad(loss * 256, evidence, retain_graph=True)[0]
        self.assertEqual(raw.item(), 0.)
        self.assertGreater(scaled.item(), 0.)
        self.assertEqual((scaled / 256).item(), 0.)  # Half-precision unscale loses it again.
        self.assertTrue(hasattr(probe, 'scaled_localization_gradients'))
        gradients, metadata = probe.scaled_localization_gradients(
            loss, {'evidence': evidence}, self.scaler(256))
        self.assertEqual(gradients['evidence'].dtype, torch.float32)
        self.assertGreater(gradients['evidence'].item(), 0.)
        self.assertAlmostEqual(gradients['evidence'].item() / 1e-8, 1., delta=.02)
        self.assertEqual(metadata['loss_scale'], 256)
        self.assertEqual(metadata['method'], 'scaled_autograd_then_fp32_unscale')
        self.assertIsNone(evidence.grad)

    def test_diagnostic_matches_actual_scaled_backward_without_accumulating_grad(self):
        self.assertTrue(hasattr(probe, 'scaled_localization_gradients'))
        for scale in (256, 512):
            parameter = torch.tensor([1.], requires_grad=True)
            evidence = parameter.to(torch.float16)
            loss = evidence.float().sum() * 1e-8
            gradients, metadata = probe.scaled_localization_gradients(
                loss, {'parameter': parameter, 'evidence': evidence}, self.scaler(scale))
            self.assertEqual(metadata['loss_scale'], scale)
            self.assertIsNone(parameter.grad)
            self.scaler(scale).scale(loss).backward()
            torch.testing.assert_close(gradients['parameter'], parameter.grad.float() / scale,
                                       rtol=0, atol=0)
            torch.testing.assert_close(gradients['evidence'], gradients['parameter'], rtol=0, atol=0)

    def test_disconnected_zero_and_nonfinite_gradients_remain_rejected(self):
        self.assertTrue(hasattr(probe, 'scaled_localization_gradients'))
        active = torch.tensor([1.], dtype=torch.float16, requires_grad=True)
        zero = torch.ones(1, requires_grad=True)
        unused = torch.ones(1, requires_grad=True)
        loss = active.float().sum() * 1e-8 + zero.sum() * 0
        gradients, _ = probe.scaled_localization_gradients(
            loss, {'active': active, 'zero': zero, 'unused': unused}, self.scaler(256))
        self.assertIsNone(gradients['unused'])
        self.assertEqual(gradients['zero'].item(), 0.)
        for bad in (gradients['unused'], gradients['zero'], torch.tensor([float('inf')])):
            values = {key: torch.ones(1) for key in
                      ('query_projection', 'key_projection', 'value_projection', 'evidence', 'value_evidence')}
            values['evidence'] = bad
            with self.assertRaisesRegex(AssertionError, 'evidence'):
                probe.validate_attention_gradients(values, step=1, value_source='feature')


if __name__ == '__main__':
    unittest.main()
