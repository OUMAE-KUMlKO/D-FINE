"""The attention continuation opts into 24 epochs without changing older protocols."""
from contextlib import contextmanager
import json
import sys
import unittest
from unittest import mock

import torch

from tests import test_g5_multiseed_training as repeat_fixture

runner = repeat_fixture.runner


class AttentionTrainingTests(unittest.TestCase):
    @contextmanager
    def attention_case(self, content=True, mode='g5_pair', epochs=24):
        with repeat_fixture.MultiSeedTrainingTests().repeat_case(
                content=content, seed=0, mode=mode, epochs=epochs) as case:
            sys.argv[sys.argv.index('--amp-init-scale') + 1] = '256'
            if content:
                case.model.frontend.content_attention = True
            yield case

    def test_twenty_four_epochs_require_explicit_repeat_and_matching_protocol(self):
        for mode in ('g5_pair', 'g5_pair_capacity'):
            runner().validate_training_protocol(mode, 'all', 24, 16, True, 24)
            for epochs, repeat, budget in ((3, True, 24), (20, True, 24),
                                            (24, True, 3), (24, True, 20),
                                            (24, False, 24), (23, True, 23)):
                with self.subTest(mode=mode, epochs=epochs, repeat=repeat, budget=budget), \
                        self.assertRaises(ValueError):
                    runner().validate_training_protocol(mode, 'all', epochs, 16, repeat, budget)
            for supervision, batch in (('normal_only', 16), ('all', 8), ('all', 32)):
                with self.subTest(mode=mode, supervision=supervision, batch=batch), \
                        self.assertRaises(ValueError):
                    runner().validate_training_protocol(mode, supervision, 24, batch, True, 24)
            runner().validate_training_protocol(mode, 'all', 1, 16)
            runner().validate_training_protocol(mode, 'all', 3, 16, True)
            runner().validate_training_protocol(mode, 'all', 20, 16, True, 20)

    def test_cli_rejects_invalid_twenty_four_epoch_options_before_setup(self):
        from src.misc import dist_utils

        base = ['train_query_content.py', '--config', 'unused.yml', '--checkpoint',
                'unused.pth', '--output-dir', 'unused', '--mode', 'g5_pair',
                '--g5-update', 'trainable', '--seed', '0', '--amp-init-scale', '256',
                '--multi-seed-epochs', '24']
        for options in ([], ['--multi-seed-repeat', '--mode', 'joint_tune'],
                        ['--multi-seed-repeat', '--g5-update', 'frozen'],
                        ['--multi-seed-repeat', '--seed', '3'],
                        ['--multi-seed-repeat', '--amp-init-scale', '1024'],
                        ['--multi-seed-repeat', '--content-supervision', 'normal_only']):
            with self.subTest(options=options), mock.patch('sys.argv', base + options), \
                    mock.patch.object(dist_utils, 'setup_distributed') as setup:
                with self.assertRaises(ValueError):
                    runner().main()
                setup.assert_not_called()

    def test_twenty_four_epochs_keep_all_updates_and_propagate_attention_metadata(self):
        with self.attention_case() as case:
            runner().main()
            case.scaler_factory.assert_called_once_with(init_scale=256, growth_interval=9697)
            status = json.loads((case.output / 'status.json').read_text())
            provenance = json.loads((case.output / 'provenance.json').read_text())
            records = [json.loads(line) for line in (case.output / 'metrics.jsonl').read_text().splitlines()]
            checkpoint = torch.load(case.output / 'last.pth', map_location='cpu')
            best = torch.load(case.output / 'best.pth', map_location='cpu')
            self.assertEqual(status['status'], 'completed')
            self.assertEqual(status['completed_epochs'], 24)
            self.assertEqual(case.train.yielded, 9696)
            for key in ('attempted_updates', 'optimizer_updates', 'ema_updates'):
                self.assertEqual(status[key], 9696)
            self.assertEqual(status['skipped_updates'], 0)
            self.assertEqual([row['epoch'] for row in records], list(range(24)))
            for epoch, row in enumerate(records):
                self.assertEqual(row['actual_updates'], 404)
                self.assertEqual(row['skipped_updates'], 0)
                self.assertEqual(row['ema_updates'], 404 * (epoch + 1))
            for payload in (status, provenance, checkpoint, best, *records):
                self.assertIs(payload['content_attention'], True)
                self.assertEqual(payload['planned_epochs'], 24)
                self.assertEqual(payload['amp_growth_interval'], 9697)
                self.assertEqual(payload['amp_init_scale'], 256)
                self.assertEqual(payload['training_seed'], 0)
                self.assertTrue(payload['multi_seed_repeat'])
            self.assertEqual(checkpoint['epoch'], 23)
            self.assertEqual(checkpoint['ema']['updates'], 9696)
            self.assertEqual([call.kwargs['epoch'] for call in case.evaluate.call_args_list],
                             list(range(-1, 24)))
            rows = [json.loads(line) for line in
                    (case.output / 'pair_trace_rank0.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 9696)
            self.assertEqual((rows[-1]['epoch'], rows[-1]['step'], rows[-1]['attempt']),
                             (23, 403, 9696))
            self.assertTrue(all(row['optimizer_updated'] for row in rows))
            self.assertTrue(all(row['skipped_updates'] == 0 for row in rows))

    def test_attention_and_c_capacity_keep_two_steps_and_record_long_plan(self):
        for content in (True, False):
            with self.subTest(content=content), \
                    self.attention_case(content, 'g5_pair_capacity') as case, \
                    mock.patch('torch.cuda.reset_peak_memory_stats'), \
                    mock.patch('torch.cuda.synchronize'), \
                    mock.patch('torch.cuda.max_memory_allocated', return_value=0):
                runner().main()
                case.scaler_factory.assert_called_once_with(init_scale=256, growth_interval=9697)
                status = json.loads((case.output / 'status.json').read_text())
                provenance = json.loads((case.output / 'provenance.json').read_text())
                for payload in (status, provenance):
                    self.assertIs(payload['content_attention'], content)
                    self.assertEqual(payload['planned_epochs'], 24)
                    self.assertEqual(payload['amp_growth_interval'], 9697)
                    self.assertEqual(payload.get('score_only_control', False), not content)
                self.assertEqual(status['capacity_steps'], 2)
                self.assertEqual(status['optimizer_updates'], 2)
                self.assertEqual(status['ema_updates'], 2)
                self.assertEqual(status['skipped_updates'], 0)
                self.assertEqual(case.train.yielded, 2)
                case.evaluate.assert_not_called()
                self.assertFalse((case.output / 'last.pth').exists())

    def test_initial_twelve_metrics_still_gate_attention_training(self):
        with self.attention_case() as case:
            metrics = {'coco_eval_bbox': [.4] * 11 + [.5]}
            case.evaluate.return_value = (metrics, None)
            with self.assertRaisesRegex(RuntimeError, 'Initial twelve COCO metrics'):
                runner().main()
            status = json.loads((case.output / 'status.json').read_text())
            self.assertEqual(status['reason'], 'initial_metrics_mismatch')
            self.assertIs(status['content_attention'], True)
            self.assertEqual(case.train.yielded, 0)
            self.assertFalse((case.output / 'last.pth').exists())


if __name__ == '__main__':
    unittest.main()
