import unittest

import torch


class SamplingG5GateProbeTests(unittest.TestCase):
    def test_gradient_summary_checks_each_tensor_and_separates_parameter_groups(self):
        from tools.probe_sampling_g5_gate import summarize_gradients
        values = {'sampler': torch.tensor([3., 4.]),
                  'gate.weight': torch.tensor([0., 12.]), 'gate.bias': torch.tensor([5.])}
        result = summarize_gradients(values, 'sampler', ('gate.weight', 'gate.bias'))
        self.assertEqual(result['sampler_gradient_norm'], 5.)
        self.assertEqual(result['gate_gradient_norm'], 13.)
        self.assertAlmostEqual(result['total_gradient_norm'], 194 ** .5, places=5)
        for bad in (None, torch.zeros(2), torch.tensor([float('nan')]),
                    torch.tensor([float('inf')])):
            with self.subTest(value=bad), self.assertRaises(AssertionError):
                summarize_gradients(dict(values, **{'gate.bias': bad}), 'sampler',
                                    ('gate.weight', 'gate.bias'))

    def test_joint_gradient_check_accepts_roundoff_but_rejects_changed_gradient(self):
        from tools.probe_sampling_g5_gate import compare_gradients
        source = torch.tensor([.01, -.02, .03])
        result = compare_gradients(source, source + 1e-8)
        self.assertTrue(result['passed'])
        with self.assertRaises(AssertionError):
            compare_gradients(source, source * 1.1)

    def test_inactive_gradients_are_rejected_even_if_their_tensor_did_not_move(self):
        from tools.probe_sampling_g5_gate import assert_inactive_gradients_absent
        model = torch.nn.Linear(2, 1)
        model(torch.ones(1, 2)).sum().backward()
        with self.assertRaises(AssertionError):
            assert_inactive_gradients_absent(model, ('weight',))
        model.bias.grad = None
        assert_inactive_gradients_absent(model, ('weight',))


if __name__ == '__main__':
    unittest.main()
