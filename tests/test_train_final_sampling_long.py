from copy import deepcopy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch
from torch import nn


class FinalSamplingLongTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = importlib.import_module('tools.train_final_sampling_long')

    def test_cosine_includes_exact_pilot_and_final_rates(self):
        rates = [self.runner.epoch_learning_rate(i) for i in range(40)]
        self.assertEqual(rates[0], 1e-5)
        self.assertEqual(rates[-1], 1e-6)
        self.assertTrue(all(a > b for a, b in zip(rates, rates[1:])))
        for epoch in (-1, 40):
            with self.assertRaises(ValueError):
                self.runner.epoch_learning_rate(epoch)

    def pilot_fixture(self):
        source = dict(checkpoint=str(self.runner.SOURCE_CHECKPOINT),
                      expected_metrics={'coco_eval_bbox': [.3] * 12})
        provenance = dict(source, checkpoint_component='ema.module', source_epoch=83,
            trainable_parameters=18432, trainable_keys=[self.runner.HEAD_WEIGHT], epochs=1,
            objective='final_boxes', pre_reference_grad=False, seed=0, world_size=8,
            absolute_data_epochs=[84], total_batch_size=16, validation_total_batch_size=32,
            learning_rate=1e-5, weight_decay=1.25e-4, clip_max_norm=.1,
            amp_init_scale=256., amp_growth_interval=10000, ema_decay=.99,
            ema_averaged_keys=[self.runner.HEAD_WEIGHT], bn_policy='eval',
            optimizer_resume=False, augmentation_restarted=False,
            all_other_parameters_frozen=True, criterion_definitions_and_matching_unchanged=True,
            all_criterion_losses_computed=True)
        metrics = {'coco_eval_bbox': [.31] * 12}
        status = dict(status='completed', epoch=0, completed_epochs=1, source_epoch=83,
            data_epoch=84, objective='final_boxes', pre_reference_grad=False,
            actual_updates=404, optimizer_updates=404, skipped_updates=0, ema_updates=404,
            learning_rate=1e-5, frozen_base_unchanged=True, bn_buffers_unchanged=True,
            source_restored_matches_source=True, source_restored_metric_deviations=[0.] * 12,
            source_restored_metrics=source['expected_metrics'],
            raw_metrics=deepcopy(metrics), metrics=deepcopy(metrics))
        return source, provenance, status

    def test_pilot_protocol_rejects_different_source_objective_or_data(self):
        source, provenance, status = self.pilot_fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'status.json').write_text(json.dumps(status))
            (root/'provenance.json').write_text(json.dumps(provenance))
            loaded = self.runner.load_pilot_results(root, source)
            self.assertEqual(loaded['status']['actual_updates'], 404)
            for key, value in dict(checkpoint='/tmp/wrong.pth', objective='all', seed=1,
                                   pre_reference_grad=True, total_batch_size=32,
                                   learning_rate=1e-4, absolute_data_epochs=[0]).items():
                bad = dict(provenance, **{key: value})
                (root/'provenance.json').write_text(json.dumps(bad))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    self.runner.load_pilot_results(root, source)

    def test_final_matching_pilot_requires_its_policy_and_initial_source_validation(self):
        source, provenance, status = self.pilot_fixture()
        policy = dict(backward_matching='Native final-layer one-to-one pairs',
            backward_normalization='Original decoder union query-count mean across ranks',
            native_criterion_unmodified=True, pre_loss_scale=1., effective_pre_loss_coefficient=0.)
        provenance.update(objective='final_matched_boxes', **policy)
        status.update(objective='final_matched_boxes', assignment_stats={'final_pairs': 100}, **policy)
        initial = dict(passed=True, metrics=source['expected_metrics'], source_epoch=83,
                       frozen_base_unchanged=True, metric_deviations=[0.]*12)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for filename, value in [('provenance.json', provenance), ('status.json', status),
                                    ('initial_validation.json', initial)]:
                (root/filename).write_text(json.dumps(value))
            loaded = self.runner.load_pilot_results(root, source, objective='final_matched_boxes')
            self.assertEqual(loaded['status']['objective'], 'final_matched_boxes')
            with self.assertRaises(ValueError):
                self.runner.load_pilot_results(root, source)
            for filename, original, key, value in [
                    ('provenance.json', provenance, 'backward_normalization', 'GT count'),
                    ('status.json', status, 'backward_matching', 'Union'),
                    ('initial_validation.json', initial, 'passed', False),
                    ('initial_validation.json', initial, 'metrics', {'coco_eval_bbox': [.2]*12})]:
                (root/filename).write_text(json.dumps(dict(original, **{key: value})))
                with self.subTest(file=filename, key=key), self.assertRaises(ValueError):
                    self.runner.load_pilot_results(root, source, objective='final_matched_boxes')
                (root/filename).write_text(json.dumps(original))

    def test_first_epoch_guard_checks_all_twelve_raw_and_ema_metrics_and_updates(self):
        _, _, status = self.pilot_fixture()
        pilot = {'status': status}
        raw, ema = deepcopy(status['raw_metrics']), deepcopy(status['metrics'])
        result = self.runner.validate_first_epoch(raw, ema, 404, 0, 404, pilot)
        self.assertTrue(result['passed'])
        self.assertEqual(result['max_metric_deviation'], 0.)
        for component in ('raw', 'ema'):
            changed_raw, changed_ema = deepcopy(raw), deepcopy(ema)
            changed = changed_raw if component == 'raw' else changed_ema
            changed['coco_eval_bbox'][11] += .01
            with self.subTest(component=component), self.assertRaises(RuntimeError):
                self.runner.validate_first_epoch(changed_raw, changed_ema, 404, 0, 404, pilot)
        with self.assertRaises(RuntimeError):
            self.runner.validate_first_epoch(raw, ema, 403, 1, 403, pilot)

    def test_protocol_requires_forty_epochs_and_original_stage2_batches(self):
        cfg = SimpleNamespace(epochs=40, yaml_cfg={
            'train_dataloader': {'total_batch_size':16, 'collate_fn':{'stop_epoch':72},
                'dataset':{'transforms':{'policy':{'epoch':72}}}},
            'val_dataloader':{'total_batch_size':32}})
        self.runner.validate_training_protocol(cfg)
        cfg.epochs = 1
        with self.assertRaises(ValueError):
            self.runner.validate_training_protocol(cfg)
        cfg.epochs = 40
        cfg.yaml_cfg['train_dataloader']['total_batch_size'] = 32
        with self.assertRaises(ValueError):
            self.runner.validate_training_protocol(cfg)

    def test_checkpoint_records_source_and_actual_long_training_state(self):
        model = nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6)
        ema = SimpleNamespace(state_dict=lambda: {'module': model.state_dict(), 'updates':16160})
        scaler = SimpleNamespace(state_dict=lambda: {'scale':256.})
        provenance = dict(checkpoint=str(self.runner.SOURCE_CHECKPOINT), pilot_results='/tmp/pilot')
        metrics = {'coco_eval_bbox': [.3] * 12}
        state = self.runner.checkpoint_state(model, ema, optimizer, scaler, 39, metrics, metrics,
                                             provenance, 16160, 0, {'passed':True})
        self.assertEqual(state['objective'], 'final_boxes')
        self.assertFalse(state['pre_reference_grad'])
        self.assertEqual(state['completed_epochs'], 40)
        self.assertEqual(state['nominal_completed_epochs'], 124)
        self.assertEqual(state['source_epoch'], 83)
        self.assertEqual(state['optimizer_updates'], 16160)
        self.assertEqual(state['learning_rate'], 1e-6)
        self.assertEqual(state['trainable_keys'], [self.runner.HEAD_WEIGHT])
        self.assertTrue(state['first_epoch_pilot_check']['passed'])
        self.assertEqual(state['pilot_results'], '/tmp/pilot')

    def test_matched_checkpoint_records_actual_objective_policy_and_epoch_counts(self):
        model = nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        ema = SimpleNamespace(state_dict=lambda: {'module':model.state_dict(), 'updates':404})
        scaler = SimpleNamespace(state_dict=lambda: {'scale':256.})
        policy = dict(backward_matching='Native final-layer one-to-one pairs',
            backward_normalization='Original decoder union query-count mean across ranks',
            native_criterion_unmodified=True)
        provenance = dict(checkpoint=str(self.runner.SOURCE_CHECKPOINT), pilot_results='/tmp/pilot',
                          objective='final_matched_boxes', **policy)
        metrics = {'coco_eval_bbox': [.3]*12}
        record = dict(assignment_stats={'final_pairs':100, 'union_pairs':130})
        state = self.runner.checkpoint_state(model, ema, optimizer, scaler, 0, metrics, metrics,
            provenance, 404, 0, {'passed':True}, matching_record=record)
        self.assertEqual(state['objective'], 'final_matched_boxes')
        for key, value in policy.items():
            self.assertEqual(state[key], value)
        self.assertEqual(state['assignment_stats'], record['assignment_stats'])
        self.assertEqual(state['trainable_keys'], [self.runner.HEAD_WEIGHT])


if __name__ == '__main__':
    unittest.main()
