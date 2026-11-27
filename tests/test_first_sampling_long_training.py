"""The sampling experiment uses the full 24-epoch G5 pair budget."""
from contextlib import contextmanager, ExitStack, nullcontext
import json
import sys
import unittest
from unittest import mock

import torch
from torch import nn

from tests import test_g5_c_control_training as fixture
from tools import train_query_content as runner


class FirstSamplingLongTrainingTests(unittest.TestCase):
    @contextmanager
    def training_case(self, mode='g5_pair', content=False):
        import src.core

        with fixture.CControlTrainingTests().main_case(content, False, mode) as case, ExitStack() as stack:
            cfg = src.core.YAMLConfig.return_value
            cfg.yaml_cfg['epochs'] = 24
            case.model.first_sampling_head = nn.Linear(3, 3, bias=False)
            case.model.first_sampling_head.max_pixels = 2.
            nn.init.zeros_(case.model.first_sampling_head.weight)
            case.model.first_sampling_enabled = True
            hook = case.model.register_forward_hook(
                lambda module, inputs, output: output + module.first_sampling_head(output))
            stack.callback(hook.remove)
            sys.argv[sys.argv.index('--seed') + 1] = '0'
            sys.argv[sys.argv.index('--amp-init-scale') + 1] = '256'
            sys.argv.extend(['--first-sampling-training', '--multi-seed-repeat', '--multi-seed-epochs', '24'])
            scaler = torch.cuda.amp.GradScaler(enabled=False)
            case.scaler_factory = stack.enter_context(mock.patch('torch.cuda.amp.GradScaler', return_value=scaler))
            stack.enter_context(mock.patch('torch.cuda.amp.autocast', side_effect=lambda **kw: nullcontext()))
            yield case

    def test_cli_requires_the_selected_long_protocol_before_distributed_setup(self):
        from src.misc import dist_utils

        base = ['train_query_content.py', '--config', 'unused.yml', '--checkpoint', 'unused.pth',
                '--output-dir', 'unused', '--mode', 'g5_pair', '--g5-update', 'trainable',
                '--seed', '0', '--amp-init-scale', '256', '--multi-seed-repeat',
                '--multi-seed-epochs', '24', '--first-sampling-training']
        for option, replacement in (('--mode', 'joint_probe'), ('--g5-update', 'frozen'),
                                     ('--seed', '1'), ('--amp-init-scale', '512'),
                                     ('--multi-seed-epochs', '20'), ('--multi-seed-repeat', None),
                                     ('--score-only-control', True), ('--first-sampling-probe', True),
                                     ('--probe-steps', '120')):
            argv = base.copy()
            if replacement is None:
                argv.remove(option)
            elif option in argv:
                argv[argv.index(option) + 1] = replacement
            else:
                argv.extend([option] if replacement is True else [option, replacement])
            with self.subTest(option=option), mock.patch('sys.argv', argv), \
                    mock.patch.object(dist_utils, 'setup_distributed') as setup:
                with self.assertRaises(ValueError):
                    runner.main()
                setup.assert_not_called()

    def test_sampling_gate_requires_enabled_bounded_head_without_content(self):
        for mismatch in ('missing', 'disabled', 'pixels', 'content', 'score_only'):
            with self.subTest(mismatch=mismatch), self.training_case(content=mismatch == 'content') as case:
                if mismatch == 'missing':
                    case.model.first_sampling_head = None
                elif mismatch == 'disabled':
                    case.model.first_sampling_enabled = False
                elif mismatch == 'pixels':
                    case.model.first_sampling_head.max_pixels = 1.
                elif mismatch == 'score_only':
                    sys.argv.remove('--first-sampling-training')
                    sys.argv.append('--score-only-control')
                with self.assertRaisesRegex(ValueError, 'sampling|content'):
                    runner.main()
                self.assertEqual(case.train.yielded, 0)
                case.evaluate.assert_not_called()

    def test_sampling_head_changes_cannot_masquerade_as_g5_updates(self):
        model = fixture.ControlDetector()
        model.first_sampling_head = nn.Linear(3, 3, bias=False)
        optimizer = torch.optim.AdamW(runner.pair_optimizer_groups(model, 'trainable'))
        ema = runner.PairEMA(model, optimizer)
        reference = runner.snapshot_pair_state(model, ema)
        with torch.no_grad():
            model.first_sampling_head.weight.add_(1)
            ema.module.first_sampling_head.weight.add_(1)
        with self.assertRaisesRegex(RuntimeError, 'G5 trainable update policy violated'):
            runner.check_pair_state(model, ema, reference, 'trainable')

    def test_full_budget_saves_last_and_best_ema_without_extending_for_a_skip(self):
        original_step = runner.scaled_step
        calls = 0

        def skip_once(*args):
            nonlocal calls
            calls += 1
            return False if calls == 405 else original_step(*args)

        with self.training_case() as case, mock.patch.object(runner, 'scaled_step', side_effect=skip_once):
            initial_state = {key: value.clone() for key, value in case.model.state_dict().items()}
            trainability = {name: parameter.requires_grad for name, parameter in case.model.named_parameters()}
            runner.main()
            case.scaler_factory.assert_called_once_with(init_scale=256, growth_interval=9697)
            status = json.loads((case.output / 'status.json').read_text())
            provenance = json.loads((case.output / 'provenance.json').read_text())
            checkpoint = torch.load(case.output / 'last.pth', map_location='cpu')
            best = torch.load(case.output / 'best.pth', map_location='cpu')
            records = [json.loads(line) for line in (case.output / 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(case.train.yielded, 9696)
            self.assertEqual(status['completed_epochs'], 24)
            self.assertEqual(status['attempted_updates'], 9696)
            self.assertEqual(status['optimizer_updates'], 9695)
            self.assertEqual(status['ema_updates'], 9695)
            self.assertEqual(status['skipped_updates'], 1)
            self.assertEqual(status['status'], 'completed')
            self.assertEqual(checkpoint['epoch'], 23)
            self.assertEqual(checkpoint['ema']['updates'], 9695)
            self.assertEqual(best['epoch'], 0)
            self.assertEqual([call.kwargs['epoch'] for call in case.evaluate.call_args_list], list(range(-1, 24)))
            self.assertEqual([row['attempted_updates'] for row in records], [404 * i for i in range(1, 25)])
            for payload in (status, provenance, checkpoint, best, *records):
                self.assertTrue(payload['first_sampling'])
                self.assertTrue(payload['first_sampling_training'])
                self.assertFalse(payload.get('score_only_control', False))
                self.assertIsNone(payload['content_head_lr'])
                self.assertEqual(payload['first_sampling_head_lr'], 1e-3)
                self.assertEqual(payload['planned_epochs'], 24)
                self.assertEqual(payload['amp_growth_interval'], 9697)
                self.assertEqual(payload['metrics_component'], 'ema.module')
                self.assertEqual(payload['saved_components'], ['model', 'ema.module'])
                self.assertEqual(payload['bn_policy'], 'eval_both')
            self.assertTrue(status['fixed_state_unchanged'])
            self.assertFalse(status['g5_state_unchanged'])
            self.assertFalse(case.model.encoder[1].training)
            self.assertEqual(trainability, {name: parameter.requires_grad for name, parameter in case.model.named_parameters()})
            for state in (checkpoint['model'], checkpoint['ema']['module']):
                self.assertGreater(state['first_sampling_head.weight'].norm(), 0)
                self.assertFalse(torch.equal(state['backbone.1.weight'], initial_state['backbone.1.weight']))
                for key in ('backbone.0.weight', 'encoder.1.running_mean', 'encoder.1.running_var'):
                    self.assertTrue(torch.equal(state[key], initial_state[key]), key)
            rows = [json.loads(line) for line in (case.output / 'pair_trace_rank0.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 9696)
            self.assertEqual((rows[-1]['epoch'], rows[-1]['step'], rows[-1]['attempt']), (23, 403, 9696))

    def test_capacity_checks_sampling_gradients_and_keeps_two_step_budget(self):
        with self.training_case('g5_pair_capacity') as case, \
                mock.patch('torch.cuda.reset_peak_memory_stats'), mock.patch('torch.cuda.synchronize'), \
                mock.patch('torch.cuda.max_memory_allocated', return_value=0):
            runner.main()
            status = json.loads((case.output / 'status.json').read_text())
            self.assertEqual(case.train.yielded, 2)
            self.assertEqual(status['capacity_steps'], 2)
            self.assertEqual(status['planned_epochs'], 24)
            self.assertEqual(status['ema_updates'], 2)
            for evidence in status['module_diagnostics']:
                for key in ('gradient_max_abs', 'parameter_max_abs_change', 'ema_max_abs_change'):
                    self.assertGreater(evidence['first_sampling_head'][key], 0)
            case.evaluate.assert_not_called()
            self.assertFalse((case.output / 'last.pth').exists())


if __name__ == '__main__':
    unittest.main()
