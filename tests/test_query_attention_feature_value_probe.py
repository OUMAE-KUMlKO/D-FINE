"""Separate K/V evidence must be audited with their actual gradient paths."""
import inspect
import unittest

import torch

from tools import probe_query_attention as probe


class FeatureValueProbeTests(unittest.TestCase):
    def test_feature_value_requires_consistent_manifest_and_config(self):
        self.assertTrue(hasattr(probe, 'validate_attention_value_source'))
        validate = probe.validate_attention_value_source
        self.assertEqual(validate({}, {}), 'evidence')
        self.assertEqual(validate({'attention_value_source': 'feature'},
                                  {'content_attention_value_source': 'feature'}), 'feature')
        for manifest, options in (({}, {'content_attention_value_source': 'feature'}),
                                   ({'attention_value_source': 'feature'}, {}),
                                   ({'attention_value_source': 'unknown'}, {})):
            with self.subTest(manifest=manifest, options=options), self.assertRaises(ValueError):
                validate(manifest, options)

    def gradients(self):
        return {name: torch.ones(2) for name in
                ('query_projection', 'key_projection', 'value_projection', 'evidence', 'value_evidence')}

    def test_feature_key_input_can_be_zero_only_on_initial_step(self):
        self.assertIn('value_source', inspect.signature(probe.validate_attention_gradients).parameters)
        gradients = self.gradients()
        gradients['query_projection'].zero_()
        gradients['evidence'].zero_()
        result = probe.validate_attention_gradients(gradients, step=0, value_source='feature')
        self.assertEqual(result['evidence'], 0.)
        self.assertGreater(result['value_evidence'], 0.)
        gradients['query_projection'].fill_(1.)
        with self.assertRaisesRegex(AssertionError, 'evidence'):
            probe.validate_attention_gradients(gradients, step=1, value_source='feature')
        gradients['evidence'].fill_(1.)
        self.assertGreater(probe.validate_attention_gradients(
            gradients, step=1, value_source='feature')['evidence'], 0.)

    def test_feature_values_must_be_connected_finite_and_nonzero_on_first_step(self):
        self.assertIn('value_source', inspect.signature(probe.validate_attention_gradients).parameters)
        for name in ('key_projection', 'value_projection', 'value_evidence'):
            for value in (None, torch.zeros(2), torch.full((2,), float('nan'))):
                gradients = self.gradients()
                gradients[name] = value
                with self.subTest(name=name, value=value), self.assertRaisesRegex(AssertionError, name):
                    probe.validate_attention_gradients(gradients, step=0, value_source='feature')
        gradients = self.gradients()
        gradients['evidence'] = None
        with self.assertRaisesRegex(AssertionError, 'evidence'):
            probe.validate_attention_gradients(gradients, step=0, value_source='feature')


if __name__ == '__main__':
    unittest.main()
