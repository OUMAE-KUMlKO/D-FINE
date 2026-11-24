"""Spatial-content studies reuse pair training with a lower initial AMP scale."""
import json
import sys
import unittest
from unittest import mock

import torch

from tests import test_g5_multiseed_training as repeat_fixture

runner = repeat_fixture.runner


class SpatialContentTrainingTests(unittest.TestCase):
    def test_pair_accepts_256_and_keeps_other_scale_and_seed_guards(self):
        for mode in ('g5_pair', 'g5_pair_capacity'):
            for seed in (0, 1, 2):
                for scale in (256, 512):
                    self.assertIsNone(runner().validate_amp_probe_options(
                        mode, None, scale, seed, multi_seed_repeat=True))
            self.assertIsNone(runner().validate_amp_probe_options(mode, None, 256, 2))
            for steps, scale, seed, repeat in ((1, 256, 0, True),
                    (None, 1024, 0, True), (None, 128, 0, True),
                    (None, 256, 3, True), (None, 256, 0, False)):
                with self.subTest(mode=mode, scale=scale, seed=seed), self.assertRaises(ValueError):
                    runner().validate_amp_probe_options(mode, steps, scale, seed, repeat)
        for mode in ('frozen', 'paired', 'capacity', 'frontend_joint',
                     'joint_tune', 'joint_capacity', 'joint_probe'):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                runner().validate_amp_probe_options(mode, None, 256, 2)

    def test_cli_rejects_256_outside_pair_before_setup(self):
        from src.misc import dist_utils
        argv = ['train_query_content.py', '--config', 'unused.yml', '--checkpoint',
                'unused.pth', '--output-dir', 'unused', '--mode', 'joint_probe',
                '--seed', '2', '--amp-init-scale', '256']
        with mock.patch('sys.argv', argv), mock.patch.object(dist_utils, 'setup_distributed') as setup:
            with self.assertRaises(ValueError):
                runner().main()
            setup.assert_not_called()

    def test_spatial_mode_and_256_are_saved_through_three_epoch_training(self):
        with repeat_fixture.MultiSeedTrainingTests().repeat_case(content=True) as case:
            case.model.frontend.content_spatial_mode = 'centered'
            case.model.frontend.content_spatial_residual = True
            sys.argv[sys.argv.index('--amp-init-scale') + 1] = '256'
            runner().main()
            case.scaler_factory.assert_called_once_with(init_scale=256)
            status = json.loads((case.output / 'status.json').read_text())
            provenance = json.loads((case.output / 'provenance.json').read_text())
            rows = [json.loads(line) for line in (case.output / 'metrics.jsonl').read_text().splitlines()]
            checkpoint = torch.load(case.output / 'last.pth', map_location='cpu')
            for payload in (status, provenance, checkpoint, *rows):
                self.assertEqual(payload['content_spatial_mode'], 'centered')
                self.assertTrue(payload['content_spatial_residual'])
                self.assertEqual(payload['amp_init_scale'], 256)
            self.assertEqual(status['completed_epochs'], 3)
            self.assertEqual(status['optimizer_updates'], 1212)
            self.assertEqual(status['ema_updates'], 1212)
            self.assertEqual(status['skipped_updates'], 0)

    def test_capacity_records_mean_mode_and_supports_legacy_frontend_without_attribute(self):
        for representation in ('mean', None):
            with self.subTest(representation=representation), \
                    repeat_fixture.MultiSeedTrainingTests().repeat_case(
                        content=True, mode='g5_pair_capacity') as case, \
                    mock.patch('torch.cuda.reset_peak_memory_stats'), \
                    mock.patch('torch.cuda.synchronize'), \
                    mock.patch('torch.cuda.max_memory_allocated', return_value=0):
                if representation is not None:
                    case.model.frontend.content_spatial_mode = representation
                sys.argv[sys.argv.index('--amp-init-scale') + 1] = '256'
                runner().main()
                case.scaler_factory.assert_called_once_with(init_scale=256)
                status = json.loads((case.output / 'status.json').read_text())
                provenance = json.loads((case.output / 'provenance.json').read_text())
                self.assertEqual(status['content_spatial_mode'], representation or 'none')
                self.assertEqual(provenance['content_spatial_mode'], representation or 'none')
                self.assertEqual(status['optimizer_updates'], 2)
                self.assertEqual(status['ema_updates'], 2)
                self.assertEqual(status['skipped_updates'], 0)
                self.assertEqual(case.train.yielded, 2)


if __name__ == '__main__':
    unittest.main()
