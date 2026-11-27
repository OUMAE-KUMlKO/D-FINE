"""Fixed boundary mass must match the actual model and survive training metadata."""
import json
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from tools import probe_query_attention as probe
from tests import test_query_attention_training as fixture


class FixedMassProtocolTests(unittest.TestCase):
    def frontend(self, mass=.01, trainable_bias=False):
        return SimpleNamespace(content_attention_fixed_mass=mass,
                               content_head=SimpleNamespace(fixed_boundary_mass=mass,
                                   semantic_bias=torch.nn.Parameter(torch.tensor(4.595),
                                                                   requires_grad=trainable_bias)))

    def test_manifest_config_and_model_agree_and_fixed_bias_is_frozen(self):
        self.assertTrue(hasattr(probe, 'validate_attention_fixed_mass'))
        check = probe.validate_attention_fixed_mass
        self.assertIsNone(check({}, {}))
        self.assertIsNone(check({}, {}, self.frontend(None, True)))
        manifest = {'attention_fixed_mass': .01}
        options = {'content_attention_fixed_mass': .01}
        self.assertEqual(check(manifest, options, self.frontend()), .01)
        for source, config, frontend in (({}, options, self.frontend()),
                                        (manifest, {}, self.frontend()),
                                        ({'attention_fixed_mass': .02},
                                         {'content_attention_fixed_mass': .02}, self.frontend(.02)),
                                        (manifest, options, self.frontend(None)),
                                        (manifest, options, self.frontend(trainable_bias=True))):
            with self.subTest(source=source, config=config), self.assertRaises(ValueError):
                check(source, config, frontend)
        frontend = self.frontend()
        frontend.content_head.fixed_boundary_mass = None
        with self.assertRaisesRegex(ValueError, 'head'):
            check(manifest, options, frontend)

    def test_fixed_mass_audit_catches_wrong_mass_and_invalid_query_weights(self):
        self.assertTrue(hasattr(probe, 'validate_fixed_attention_mass'))
        valid = torch.ones(1, 3, 4, 3, 3, dtype=torch.bool)
        valid[:, 1, :2] = False
        valid[:, 2] = False
        weights = torch.zeros(1, 3, 37)
        weights[..., 0] = torch.tensor([.99, .99, 1.])
        weights[..., 1:] = valid.flatten(2).float() * (
            .01 / valid.flatten(2).sum(-1).clamp_min(1))[..., None]
        probe.validate_fixed_attention_mass(weights, valid, .01)
        wrong_invalid = weights.clone()
        wrong_invalid[0, 2, -1] = .001
        wrong_semantic = weights.clone()
        wrong_semantic[0, 0, 0] = .98
        for changed in (weights * .5, wrong_invalid, wrong_semantic):
            with self.assertRaises(AssertionError):
                probe.validate_fixed_attention_mass(changed, valid, .01)
        changed = weights.clone()
        changed[0, 1, 1] = .0001  # Invalid token on an otherwise valid query.
        changed[0, 1, -1] -= .0001
        with self.assertRaises(AssertionError):
            probe.validate_fixed_attention_mass(changed, valid, .01)

    def test_ten_epoch_run_records_fixed_mass_in_all_training_artifacts(self):
        with fixture.AttentionTrainingTests().attention_case(epochs=10) as case:
            case.model.frontend.content_attention_value_source = 'feature'
            case.model.frontend.content_attention_fixed_mass = .01
            fixture.runner().main()
            status = json.loads((case.output / 'status.json').read_text())
            provenance = json.loads((case.output / 'provenance.json').read_text())
            records = [json.loads(line) for line in (case.output / 'metrics.jsonl').read_text().splitlines()]
            checkpoint = torch.load(case.output / 'last.pth', map_location='cpu')
            for payload in (status, provenance, checkpoint, *records):
                self.assertEqual(payload['content_attention_fixed_mass'], .01)
                self.assertEqual(payload['content_attention_value_source'], 'feature')
            self.assertEqual(status['completed_epochs'], 10)
            self.assertEqual(status['optimizer_updates'], 4040)
            self.assertEqual(status['skipped_updates'], 0)
            case.scaler_factory.assert_called_once_with(init_scale=256, growth_interval=4041)

    def test_default_capacity_metadata_is_none(self):
        with fixture.AttentionTrainingTests().attention_case(mode='g5_pair_capacity', epochs=10) as case, \
                mock.patch('torch.cuda.reset_peak_memory_stats'), \
                mock.patch('torch.cuda.synchronize'), \
                mock.patch('torch.cuda.max_memory_allocated', return_value=0):
            fixture.runner().main()
            status = json.loads((case.output / 'status.json').read_text())
            self.assertIsNone(status['content_attention_fixed_mass'])
            self.assertEqual(status['optimizer_updates'], 2)
            case.evaluate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
