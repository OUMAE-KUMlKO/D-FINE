"""A saved 120-attempt sampling probe must not change the legacy AMP probe."""
from contextlib import nullcontext
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch
from torch import nn

from tests import test_g5_c_control_training as fixture
from tools import train_query_content as runner


class FirstSamplingTrainingTests(unittest.TestCase):
    def test_sampling_probe_has_explicit_bounded_protocol(self):
        self.assertIn('first_sampling_probe', inspect.signature(runner.validate_amp_probe_options).parameters)
        self.assertEqual(runner.validate_amp_probe_options('joint_probe', None, 256, 0,
                                                         first_sampling_probe=True), 120)
        for mode, steps, scale, seed in (('joint_tune', None, 256, 0), ('joint_probe', 119, 256, 0),
                                         ('joint_probe', 120, 512, 0), ('joint_probe', 120, 256, 2)):
            with self.subTest(mode=mode, steps=steps, scale=scale, seed=seed), self.assertRaises(ValueError):
                runner.validate_amp_probe_options(mode, steps, scale, seed, first_sampling_probe=True)

    def test_archived_c_only_allows_requested_new_sampling_head(self):
        self.assertIn('new_prefix', inspect.signature(runner.load_c_checkpoint).parameters)
        original = fixture.ControlDetector()
        extended = fixture.ControlDetector()
        extended.first_sampling_head = nn.Linear(3, 3, bias=False)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'C.pth'
            torch.save({'ema': {'module': original.state_dict()}, 'epoch': 36}, path)
            with self.assertRaises(ValueError):
                runner.load_c_checkpoint(extended, path)
            loaded = runner.load_c_checkpoint(extended, path, new_prefix='first_sampling_head.')
            self.assertEqual(loaded['initialized_new_keys'], ['first_sampling_head.weight'])
            for key, value in original.state_dict().items():
                torch.testing.assert_close(value, extended.state_dict()[key], rtol=0, atol=0)
            extended.frontend.content_head = nn.Linear(3, 3)
            with self.assertRaises(ValueError):
                runner.load_c_checkpoint(extended, path, new_prefix='first_sampling_head.')

    def test_sampling_head_has_the_existing_new_head_learning_rate(self):
        model = fixture.ControlDetector()
        model.first_sampling_head = nn.Linear(3, 3, bias=False)
        groups = runner.query_optimizer_groups(model)
        selected = [group for group in groups if any(p is model.first_sampling_head.weight
                                                     for p in group['params'])]
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]['lr'], 1e-3)
        self.assertEqual(selected[0]['name'], 'first_sampling_head')

    def test_probe_saves_raw_and_ema_after_exactly_120_attempts_even_with_skip(self):
        import src.core
        for skip in (False, True):
            with self.subTest(skip=skip), fixture.CControlTrainingTests().main_case(False, False, 'joint_probe') as case:
                cfg = src.core.YAMLConfig.return_value
                cfg.yaml_cfg['epochs'] = 4
                cfg.yaml_cfg['DFINEBoundaryScore'] = {'first_sampling': True, 'first_sampling_max_pixels': 2.}
                case.model.first_sampling_head = nn.Linear(3, 3, bias=False)
                case.model.first_sampling_head.max_pixels = 2.
                nn.init.zeros_(case.model.first_sampling_head.weight)
                case.model.first_sampling_enabled = True
                hook = case.model.register_forward_hook(
                    lambda module, inputs, output: output + module.first_sampling_head(output))
                sys.argv[:] = ['train_query_content.py', '--config', 'unused.yml', '--checkpoint', 'unused.pth',
                               '--output-dir', str(case.output), '--seed', '0', '--mode', 'joint_probe',
                               '--amp-init-scale', '256', '--first-sampling-probe']
                case.evaluate.side_effect = [({'coco_eval_bbox': [.4] * 12}, None),
                                             ({'coco_eval_bbox': [.41] * 12}, None)]
                scaler = torch.cuda.amp.GradScaler(enabled=False)
                original_step = runner.scaled_step
                count = 0
                def step(*args):
                    nonlocal count
                    count += 1
                    return False if skip and count == 2 else original_step(*args)
                try:
                    with mock.patch('torch.cuda.amp.GradScaler', return_value=scaler), \
                            mock.patch('torch.cuda.amp.autocast', side_effect=lambda **kw: nullcontext()), \
                            mock.patch.object(runner, 'scaled_step', side_effect=step):
                        runner.main()
                finally:
                    hook.remove()
                status = json.loads((case.output / 'status.json').read_text())
                provenance = json.loads((case.output / 'provenance.json').read_text())
                checkpoint = torch.load(case.output / 'last.pth', map_location='cpu')
                self.assertEqual(case.train.yielded, 120)
                self.assertEqual(status['attempted_updates'], 120)
                self.assertEqual(status['optimizer_updates'], 120-int(skip))
                self.assertEqual(status['ema_updates'], 120-int(skip))
                self.assertEqual(status['skipped_updates'], int(skip))
                self.assertEqual(status['completed_epochs'], 0)
                self.assertTrue(status['saved_trained_checkpoint'])
                self.assertTrue(status['validated_after_probe'])
                self.assertFalse(status['transient_weights_discarded'])
                self.assertTrue(provenance['save_trained_checkpoint'])
                self.assertEqual(provenance['comparison_variable'], 'first_stride8_sampling')
                self.assertEqual(checkpoint['metrics']['coco_eval_bbox'], [.41] * 12)
                self.assertEqual(checkpoint['metrics_component'], 'ema.module')
                self.assertGreater(checkpoint['model']['first_sampling_head.weight'].norm(), 0)
                self.assertGreater(checkpoint['ema']['module']['first_sampling_head.weight'].norm(), 0)
                self.assertFalse(case.model.encoder[1].training)
                self.assertEqual([call.kwargs['epoch'] for call in case.evaluate.call_args_list], [-1, 0])


if __name__ == '__main__':
    unittest.main()
