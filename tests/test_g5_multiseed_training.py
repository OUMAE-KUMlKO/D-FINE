"""Opt-in three/twenty-epoch repeats preserve the original one-epoch protocol."""
from contextlib import contextmanager, ExitStack, nullcontext
import inspect
import json
import sys
import unittest
from unittest import mock

import torch

from tests import test_g5_c_control_training as control_fixture

runner = control_fixture.runner


class MultiSeedTrainingTests(unittest.TestCase):
    def require_repeat_api(self):
        for name in ('validate_g5_pair_options', 'validate_training_protocol',
                     'validate_amp_probe_options'):
            self.assertIn('multi_seed_repeat', inspect.signature(getattr(runner(), name)).parameters)

    @contextmanager
    def repeat_case(self, content=False, seed=0, mode='g5_pair', epochs=3):
        import src.core

        with control_fixture.CControlTrainingTests().main_case(content, not content, mode) as case, ExitStack() as stack:
            sys.argv.extend(['--multi-seed-repeat'])
            if epochs != 3:
                sys.argv.extend(['--multi-seed-epochs', str(epochs)])
            sys.argv[sys.argv.index('--seed') + 1] = str(seed)
            case.cfg = src.core.YAMLConfig.return_value
            case.cfg.yaml_cfg['epochs'] = epochs
            cpu_scaler = torch.cuda.amp.GradScaler(enabled=False)
            case.scaler_factory = stack.enter_context(mock.patch('torch.cuda.amp.GradScaler', return_value=cpu_scaler))
            stack.enter_context(mock.patch('torch.cuda.amp.autocast', side_effect=lambda **kw: nullcontext()))
            yield case

    def test_repeat_requires_trainable_pair_seed_zero_one_or_two_and_exact_protocol(self):
        self.require_repeat_api()
        for mode in ('g5_pair', 'g5_pair_capacity'):
            for seed in (0, 1, 2):
                for control in (False, True):
                    runner().validate_g5_pair_options(mode, 'trainable', seed, control, True)
                runner().validate_training_protocol(mode, 'all', 3, 16, True)
                self.assertIsNone(runner().validate_amp_probe_options(mode, None, 512, seed, True))
            for seed, policy in ((-1, 'trainable'), (3, 'trainable'), (0, 'frozen'), (2, None)):
                with self.subTest(mode=mode, seed=seed, policy=policy), self.assertRaises(ValueError):
                    runner().validate_g5_pair_options(mode, policy, seed, multi_seed_repeat=True)
            for supervision, epochs, batch in (('normal_only', 3, 16), ('all', 1, 16),
                                                ('all', 2, 16), ('all', 4, 16),
                                                ('all', 3, 8), ('all', 3, 32)):
                with self.subTest(mode=mode, epochs=epochs, batch=batch), self.assertRaises(ValueError):
                    runner().validate_training_protocol(mode, supervision, epochs, batch, True)
            for steps, scale, seed in ((2, 512, 0), (None, 1024, 0),
                                       (None, 512, -1), (None, 512, 3)):
                with self.assertRaises(ValueError):
                    runner().validate_amp_probe_options(mode, steps, scale, seed, True)
        for mode in ('frozen', 'paired', 'capacity', 'frontend_joint',
                     'joint_tune', 'joint_capacity', 'joint_probe'):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                runner().validate_g5_pair_options(mode, None, 0, multi_seed_repeat=True)

    def test_default_pair_retains_seed_two_one_epoch_and_existing_control_policy(self):
        self.require_repeat_api()
        for mode in ('g5_pair', 'g5_pair_capacity'):
            for policy in ('frozen', 'trainable'):
                runner().validate_g5_pair_options(mode, policy, 2)
                runner().validate_training_protocol(mode, 'all', 1, 16)
                self.assertIsNone(runner().validate_amp_probe_options(mode, None, 512, 2))
                for seed in (0, 1):
                    with self.assertRaises(ValueError):
                        runner().validate_g5_pair_options(mode, policy, seed)
                    with self.assertRaises(ValueError):
                        runner().validate_amp_probe_options(mode, None, 512, seed)
            with self.assertRaises(ValueError):
                runner().validate_training_protocol(mode, 'all', 3, 16)
            with self.assertRaises(ValueError):
                runner().validate_g5_pair_options(mode, 'frozen', 2, score_only_control=True)

    def test_twenty_epochs_requires_explicit_repeat_and_matching_config_budget(self):
        self.assertIn('multi_seed_epochs', inspect.signature(runner().validate_training_protocol).parameters)
        for mode in ('g5_pair', 'g5_pair_capacity'):
            runner().validate_training_protocol(mode, 'all', 20, 16, True, 20)
            for epochs, repeat, budget in ((3, True, 20), (20, True, 3),
                                            (20, False, 20), (10, True, 10)):
                with self.subTest(mode=mode, epochs=epochs, repeat=repeat, budget=budget), self.assertRaises(ValueError):
                    runner().validate_training_protocol(mode, 'all', epochs, 16, repeat, budget)
        from src.misc import dist_utils
        argv = ['train_query_content.py', '--config', 'unused.yml', '--checkpoint', 'unused.pth',
                '--output-dir', 'unused', '--mode', 'g5_pair', '--g5-update', 'trainable',
                '--seed', '2', '--amp-init-scale', '512', '--multi-seed-epochs', '20']
        with mock.patch('sys.argv', argv), mock.patch.object(dist_utils, 'setup_distributed') as setup:
            with self.assertRaises(ValueError):
                runner().main()
            setup.assert_not_called()

    def test_twenty_epoch_run_preserves_full_update_budget_and_records_plan(self):
        with self.repeat_case(content=True, seed=2, epochs=20) as case:
            runner().main()
            status = json.loads((case.output / 'status.json').read_text())
            provenance = json.loads((case.output / 'provenance.json').read_text())
            records = [json.loads(line) for line in (case.output / 'metrics.jsonl').read_text().splitlines()]
            checkpoint = torch.load(case.output / 'last.pth', map_location='cpu')
            self.assertEqual(case.train.yielded, 8080)
            self.assertEqual(status['completed_epochs'], 20)
            for key in ('attempted_updates', 'optimizer_updates', 'ema_updates'):
                self.assertEqual(status[key], 8080)
            self.assertEqual(status['skipped_updates'], 0)
            self.assertEqual([row['epoch'] for row in records], list(range(20)))
            for epoch, row in enumerate(records):
                self.assertEqual(row['actual_updates'], 404)
                self.assertEqual(row['ema_updates'], 404 * (epoch + 1))
            for payload in (status, provenance, checkpoint, *records):
                self.assertEqual(payload['planned_epochs'], 20)
                self.assertEqual(payload['amp_growth_interval'], 8081)
                self.assertTrue(payload['multi_seed_repeat'])
            self.assertEqual(checkpoint['epoch'], 19)
            self.assertEqual(checkpoint['ema']['updates'], 8080)
            self.assertEqual([call.kwargs['epoch'] for call in case.evaluate.call_args_list], list(range(-1, 20)))
            rows = [json.loads(line) for line in (case.output / 'pair_trace_rank0.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 8080)
            self.assertEqual((rows[-1]['epoch'], rows[-1]['step'], rows[-1]['attempt']), (19, 403, 8080))

    def test_twenty_epoch_capacity_remains_two_steps_with_long_plan(self):
        with self.repeat_case(mode='g5_pair_capacity', epochs=20) as case, \
                mock.patch('torch.cuda.reset_peak_memory_stats'), \
                mock.patch('torch.cuda.synchronize'), \
                mock.patch('torch.cuda.max_memory_allocated', return_value=0):
            runner().main()
            case.scaler_factory.assert_called_once_with(init_scale=512, growth_interval=8081)
            status = json.loads((case.output / 'status.json').read_text())
            self.assertEqual(status['planned_epochs'], 20)
            self.assertEqual(status['amp_growth_interval'], 8081)
            self.assertEqual(status['capacity_steps'], 2)
            self.assertEqual(status['optimizer_updates'], 2)
            self.assertEqual(case.train.yielded, 2)
            case.evaluate.assert_not_called()

    def test_cli_rejects_invalid_repeat_options_before_distributed_setup(self):
        self.require_repeat_api()
        from src.misc import dist_utils

        for options in (['--mode', 'joint_tune'],
                        ['--mode', 'g5_pair', '--g5-update', 'frozen', '--amp-init-scale', '512'],
                        ['--mode', 'g5_pair', '--g5-update', 'trainable', '--seed', '3',
                         '--amp-init-scale', '512'],
                        ['--mode', 'g5_pair', '--g5-update', 'trainable'],
                        ['--mode', 'g5_pair', '--g5-update', 'trainable', '--amp-init-scale', '512',
                         '--content-supervision', 'normal_only']):
            argv = ['train_query_content.py', '--config', 'unused.yml', '--checkpoint',
                    'unused.pth', '--output-dir', 'unused', '--multi-seed-repeat'] + options
            with self.subTest(options=options), mock.patch('sys.argv', argv), \
                    mock.patch.object(dist_utils, 'setup_distributed') as setup:
                with self.assertRaises(ValueError):
                    runner().main()
                setup.assert_not_called()

    def test_c_and_b_run_three_real_cpu_epochs_and_preserve_trace_ema_and_checkpoints(self):
        self.require_repeat_api()
        for content, seed in ((False, 0), (True, 1)):
            with self.subTest(content=content, seed=seed), self.repeat_case(content, seed) as case:
                initial_state = {key: value.clone() for key, value in case.model.state_dict().items()}
                trainability = {name: parameter.requires_grad for name, parameter in case.model.named_parameters()}
                metrics = [{'coco_eval_bbox': [ap] * 12} for ap in (.4, .42, .43, .41)]
                case.evaluate.side_effect = [(value, None) for value in metrics]
                with mock.patch.object(case.cfg.criterion, 'forward', wraps=case.cfg.criterion.forward) as loss:
                    runner().main()
                case.scaler_factory.assert_called_once_with(init_scale=512)
                self.assertEqual(case.train.yielded, 1212)
                self.assertEqual([call.kwargs['epoch'] for call in case.evaluate.call_args_list], [-1, 0, 1, 2])
                self.assertEqual([call.kwargs['global_step'] for call in loss.call_args_list], list(range(1212)))
                self.assertEqual([call.kwargs['step'] for call in loss.call_args_list], list(range(404)) * 3)
                status = json.loads((case.output / 'status.json').read_text())
                provenance = json.loads((case.output / 'provenance.json').read_text())
                records = [json.loads(line) for line in (case.output / 'metrics.jsonl').read_text().splitlines()]
                checkpoint = torch.load(case.output / 'last.pth', map_location='cpu')
                best = torch.load(case.output / 'best.pth', map_location='cpu')
                self.assertEqual(status['status'], 'completed')
                self.assertEqual(status['completed_epochs'], 3)
                for key in ('attempted_updates', 'optimizer_updates', 'ema_updates'):
                    self.assertEqual(status[key], 1212)
                self.assertEqual(status['skipped_updates'], 0)
                self.assertEqual(len(records), 3)
                for epoch, record in enumerate(records):
                    self.assertEqual(record['epoch'], epoch)
                    self.assertEqual(record['actual_updates'], 404)
                    self.assertEqual(record['skipped_updates'], 0)
                    for key in ('attempted_updates', 'total_actual_updates', 'ema_updates'):
                        self.assertEqual(record[key], 404 * (epoch + 1))
                    self.assertEqual(record['metrics'], metrics[epoch + 1])
                for payload in (status, provenance, checkpoint, best, *records):
                    self.assertNotIn('amp_growth_interval', payload)
                    self.assertTrue(payload['multi_seed_repeat'])
                    self.assertEqual(payload['training_seed'], seed)
                    self.assertEqual(payload['planned_epochs'], 3)
                    self.assertEqual(payload['g5_update'], 'trainable')
                    self.assertEqual(payload['amp_init_scale'], 512)
                    self.assertEqual(payload['bn_policy'], 'eval_both')
                    self.assertEqual(payload.get('score_only_control', False), not content)
                self.assertEqual(provenance['model_init_seed'], seed)
                self.assertEqual(case.cfg.train_dataloader.generator.initial_seed(), seed)
                self.assertEqual(provenance['epochs'], 3)
                self.assertEqual(checkpoint['epoch'], 2)
                self.assertEqual(best['epoch'], 1)
                self.assertEqual(checkpoint['ema']['updates'], 1212)
                self.assertTrue(status['fixed_state_unchanged'])
                self.assertFalse(status['g5_state_unchanged'])
                self.assertFalse(case.model.encoder[1].training)
                self.assertEqual(trainability, {name: parameter.requires_grad
                                               for name, parameter in case.model.named_parameters()})
                for key in ('backbone.0.weight', 'encoder.1.running_mean', 'encoder.1.running_var'):
                    for state in (checkpoint['model'], checkpoint['ema']['module']):
                        self.assertTrue(torch.equal(state[key], initial_state[key]), key)
                for state in (checkpoint['model'], checkpoint['ema']['module']):
                    self.assertFalse(torch.equal(state['backbone.1.weight'], initial_state['backbone.1.weight']))
                    self.assertEqual(any(key.startswith(runner().CONTENT_PREFIX) for key in state), content)
                rows = [json.loads(line) for line in
                        (case.output / 'pair_trace_rank0.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows), 1212)
                for index, row in enumerate(rows):
                    self.assertEqual((row['epoch'], row['step'], row['attempt']),
                                     (index // 404, index % 404, index + 1))
                    self.assertEqual(row['optimizer_updates'], index + 1)
                    self.assertEqual(row['ema_updates'], index + 1)
                    self.assertEqual(row['skipped_updates'], 0)
                    self.assertTrue(row['optimizer_updated'])

    def test_repeat_records_skipped_update_without_extending_three_epoch_budget(self):
        self.require_repeat_api()
        step = runner().scaled_step
        calls = 0

        def skip_once(*args):
            nonlocal calls
            calls += 1
            return False if calls == 405 else step(*args)

        with self.repeat_case(seed=2) as case, mock.patch.object(runner(), 'scaled_step', side_effect=skip_once):
            runner().main()
            status = json.loads((case.output / 'status.json').read_text())
            self.assertEqual(case.train.yielded, 1212)
            self.assertEqual(status['attempted_updates'], 1212)
            self.assertEqual(status['optimizer_updates'], 1211)
            self.assertEqual(status['ema_updates'], 1211)
            self.assertEqual(status['skipped_updates'], 1)
            records = [json.loads(line) for line in (case.output / 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([row['actual_updates'] for row in records], [404, 403, 404])
            self.assertEqual([row['skipped_updates'] for row in records], [0, 1, 0])
            rows = [json.loads(line) for line in (case.output / 'pair_trace_rank0.jsonl').read_text().splitlines()]
            self.assertFalse(rows[404]['optimizer_updated'])
            self.assertEqual(rows[404]['ema_updates'], 404)
            self.assertEqual(rows[-1]['attempt'], 1212)

    def test_repeat_capacity_keeps_two_real_steps_and_records_three_epoch_plan(self):
        self.require_repeat_api()
        with self.repeat_case(mode='g5_pair_capacity') as case, \
                mock.patch('torch.cuda.reset_peak_memory_stats'), \
                mock.patch('torch.cuda.synchronize'), \
                mock.patch('torch.cuda.max_memory_allocated', return_value=0):
            runner().main()
            status = json.loads((case.output / 'status.json').read_text())
            self.assertEqual(status['capacity_steps'], 2)
            self.assertEqual(status['optimizer_updates'], 2)
            self.assertEqual(status['ema_updates'], 2)
            self.assertEqual(status['training_scale'], 800)
            self.assertTrue(status['multi_seed_repeat'])
            self.assertEqual(status['training_seed'], 0)
            self.assertEqual(status['planned_epochs'], 3)
            self.assertEqual(case.train.yielded, 2)
            case.evaluate.assert_not_called()
            self.assertFalse((case.output / 'last.pth').exists())


if __name__ == '__main__':
    unittest.main()
