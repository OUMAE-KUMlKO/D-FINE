import importlib
import importlib.util
import unittest

import torch


class ConfidenceGateTests(unittest.TestCase):
    def test_confidence_and_uniform_match_energy_without_mutation_and_handle_zero_delta(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.evaluate_new_content_confidence_gate'),
                             'new-residual confidence/energy control is missing')
        module = importlib.import_module('tools.evaluate_new_content_confidence_gate')
        delta = torch.tensor([[[1., 2.], [-3., 4.], [2., -1.]], [[0., 0.], [0., 0.], [0., 0.]]])
        confidence = torch.tensor([[.2, .5, .9], [0., .4, 1.]])
        original_delta, original_confidence = delta.clone(), confidence.clone()
        gated, _ = module.gate_new_delta(delta, confidence, 'confidence')
        uniform, details = module.gate_new_delta(delta, confidence, 'energy_matched')
        torch.testing.assert_close(gated, delta*confidence[..., None], rtol=0, atol=0)
        torch.testing.assert_close(gated.square().sum((1, 2)), uniform.square().sum((1, 2)), rtol=1e-6, atol=1e-7)
        self.assertFalse(torch.equal(gated[0], uniform[0]))
        self.assertTrue(torch.equal(delta, original_delta))
        self.assertTrue(torch.equal(confidence, original_confidence))
        self.assertNotEqual(gated.data_ptr(), delta.data_ptr())
        self.assertNotEqual(uniform.data_ptr(), delta.data_ptr())
        self.assertTrue(torch.isfinite(uniform).all())
        self.assertEqual(details['alpha'][1].item(), 0.)
        self.assertEqual(uniform[1].count_nonzero().item(), 0)


if __name__ == '__main__':
    unittest.main()
