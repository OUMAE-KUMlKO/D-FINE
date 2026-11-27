"""The selected 10-epoch V256 screen preserves update and initialization guards."""
import json
import sys
import unittest
from unittest import mock

import torch

from tests import test_query_attention_training as fixture

runner = fixture.runner


class FeatureValueTrainingTests(unittest.TestCase):
    def test_ten_epochs_require_explicit_repeat_and_matching_budget(self):
        for mode in ('g5_pair', 'g5_pair_capacity'):
            runner().validate_training_protocol(mode, 'all', 10, 16, True, 10)
            for epochs, repeat, budget in ((3, True, 10), (10, True, 3),
                                          (10, False, 10), (9, True, 9)):
                with self.subTest(mode=mode, epochs=epochs, repeat=repeat, budget=budget), \
                        self.assertRaises(ValueError):
                    runner().validate_training_protocol(mode, 'all', epochs, 16, repeat, budget)

    def test_ten_epochs_keep_4040_updates_and_record_value_source(self):
        with fixture.AttentionTrainingTests().attention_case(epochs=10) as case:
            case.model.frontend.content_attention_value_source = 'feature'
            runner().main()
            case.scaler_factory.assert_called_once_with(init_scale=256, growth_interval=4041)
            status = json.loads((case.output / 'status.json').read_text())
            provenance = json.loads((case.output / 'provenance.json').read_text())
            records = [json.loads(line) for line in (case.output / 'metrics.jsonl').read_text().splitlines()]
            checkpoint = torch.load(case.output / 'last.pth', map_location='cpu')
            self.assertEqual(status['status'], 'completed')
            self.assertEqual(status['completed_epochs'], 10)
            self.assertEqual(case.train.yielded, 4040)
            for key in ('attempted_updates', 'optimizer_updates', 'ema_updates'):
                self.assertEqual(status[key], 4040)
            self.assertEqual(status['skipped_updates'], 0)
            for payload in (status, provenance, checkpoint, *records):
                self.assertEqual(payload['content_attention_value_source'], 'feature')
                self.assertEqual(payload['planned_epochs'], 10)
                self.assertEqual(payload['amp_growth_interval'], 4041)
            self.assertEqual([row['epoch'] for row in records], list(range(10)))
            self.assertEqual(checkpoint['ema']['updates'], 4040)
            self.assertEqual([call.kwargs['epoch'] for call in case.evaluate.call_args_list],
                             list(range(-1, 10)))

    def test_capacity_reports_default_evidence_source_without_extra_training(self):
        with fixture.AttentionTrainingTests().attention_case(mode='g5_pair_capacity', epochs=10) as case, \
                mock.patch('torch.cuda.reset_peak_memory_stats'), \
                mock.patch('torch.cuda.synchronize'), \
                mock.patch('torch.cuda.max_memory_allocated', return_value=0):
            runner().main()
            case.scaler_factory.assert_called_once_with(init_scale=256, growth_interval=4041)
            status = json.loads((case.output / 'status.json').read_text())
            self.assertEqual(status['content_attention_value_source'], 'evidence')
            self.assertEqual(status['capacity_steps'], 2)
            self.assertEqual(case.train.yielded, 2)
            case.evaluate.assert_not_called()

    def test_feature_screen_still_rejects_incorrect_initial_metrics(self):
        with fixture.AttentionTrainingTests().attention_case(epochs=10) as case:
            case.model.frontend.content_attention_value_source = 'feature'
            case.evaluate.return_value = ({'coco_eval_bbox': [.4] * 11 + [.5]}, None)
            with self.assertRaisesRegex(RuntimeError, 'Initial twelve COCO metrics'):
                runner().main()
            status = json.loads((case.output / 'status.json').read_text())
            self.assertEqual(status['reason'], 'initial_metrics_mismatch')
            self.assertEqual(status['content_attention_value_source'], 'feature')
            self.assertEqual(case.train.yielded, 0)


if __name__ == '__main__':
    unittest.main()
