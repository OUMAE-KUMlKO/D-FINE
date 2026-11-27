"""The attention/C comparison keeps observed gains separate from protocol validity."""
from copy import deepcopy
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


GROUPS = ('attention', 'C')
UPDATES = 24 * 404


class AttentionTrainingComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Shared, immutable baseline: no full training trajectory files are created.
        cls.rank_traces = [[dict(rank=rank, epoch=i // 404, step=i % 404, attempt=i + 1,
            optimizer_updated=True, optimizer_updates=i + 1, ema_updates=i + 1,
            skipped_updates=0, nonfinite_gradients=[], loss=1., grad_norm=.2,
            image_ids=[i * 16 + rank * 2, i * 16 + rank * 2 + 1], input_hw=[640, 640])
            for i in range(UPDATES)] for rank in range(8)]

    def module(self):
        name = 'tools.compare_query_attention_training'
        self.assertIsNotNone(importlib.util.find_spec(name), 'The comparison tool must exist')
        return importlib.import_module(name)

    def fixture(self):
        initials = {g: {'coco_eval_bbox': [.2971 if g == 'attention' else .2970] * 12}
                    for g in GROUPS}
        manifest = dict(groups_in_order=list(GROUPS), seed=0, epochs=24, primary_epoch=24,
            updates_per_epoch=404, expected_updates_per_group=UPDATES,
            shared_initial_tensors_equal=True, expected_initial_metrics=deepcopy(initials),
            amp_init_scale=256, amp_growth_interval=9697)
        statuses, records, capacities = {}, {}, {}
        for group in GROUPS:
            mode = dict(content_attention=group == 'attention', content_spatial_mode='none',
                        content_spatial_residual=False)
            if group == 'C':
                mode['score_only_control'] = True
            records[group] = [dict(epoch=i, completed_epochs=i + 1,
                metrics={'coco_eval_bbox': [initials[group]['coco_eval_bbox'][0] + (i + 1) * .001] * 12},
                actual_updates=404, skipped_updates=0, total_actual_updates=404 * (i + 1),
                total_skipped_updates=0, attempted_updates=404 * (i + 1),
                ema_updates=404 * (i + 1), fixed_state_unchanged=True, g5_state_unchanged=False)
                for i in range(24)]
            statuses[group] = dict(status='completed', mode='g5_pair', g5_update='trainable',
                content_supervision='all', completed_epochs=24, total_batch_size=16,
                optimizer_updates=UPDATES, attempted_updates=UPDATES, ema_updates=UPDATES,
                skipped_updates=0, amp_init_scale=256, amp_growth_interval=9697,
                bn_policy='eval_both', gradient_scope='native_all_parameters',
                fixed_state_unchanged=True, g5_state_unchanged=False, multi_seed_repeat=True,
                training_seed=0, planned_epochs=24, metrics=deepcopy(records[group][-1]['metrics']), **mode)
            capacities[group] = dict(status='completed', mode='g5_pair_capacity', capacity_steps=2,
                optimizer_updates=2, ema_updates=2, skipped_updates=0, diagnostics_passed=True,
                total_batch_size=16, training_scale=800, amp_init_scale=256, amp_growth_interval=9697,
                fixed_state_unchanged=True, g5_state_unchanged=False, **mode)
        traces = {g: self.rank_traces for g in GROUPS}
        return manifest, initials, statuses, records, traces, capacities

    def alter_trace(self, args, group='attention', rank=7, index=UPDATES - 1, **changes):
        args[4][group] = list(args[4][group])
        args[4][group][rank] = list(args[4][group][rank])
        args[4][group][rank][index] = {**args[4][group][rank][index], **changes}

    def test_accepts_different_but_correct_initial_metrics(self):
        args = self.fixture()
        result = self.module().compare_runs(*args)
        self.assertTrue(result['comparable'], result['reasons'])
        self.assertEqual(result['initial_metrics'], args[1])
        self.assertAlmostEqual(result['initial_attention_minus_C']['AP'], .01)
        self.assertEqual(len(result['epochs']), 24)
        self.assertAlmostEqual(result['epochs'][-1]['own_initial_to_epoch']['attention']['AP'], 2.4)
        self.assertAlmostEqual(result['epochs'][-1]['attention_minus_C']['AP'], .01)
        self.assertAlmostEqual(result['epochs'][-1]['difference_change_from_initial']['AP'], 0.)

    def test_rejects_original_tensor_mismatch_and_wrong_initial_twelfth_metric(self):
        for problem in ('shared_tensors', 'initial'):
            args = self.fixture()
            if problem == 'shared_tensors':
                args[0]['shared_initial_tensors_equal'] = False
            else:
                args[1]['C']['coco_eval_bbox'][11] += .01
            with self.subTest(problem=problem):
                result = self.module().compare_runs(*args)
                self.assertFalse(result['comparable'])
                self.assertTrue(result['reasons'])

    def test_skip_is_not_comparable_but_preserves_metrics(self):
        args = self.fixture()
        args[2]['attention'].update(skipped_updates=1, optimizer_updates=UPDATES - 1,
                                    ema_updates=UPDATES - 1)
        args[3]['attention'][-1].update(actual_updates=403, skipped_updates=1,
            total_actual_updates=UPDATES - 1, total_skipped_updates=1, ema_updates=UPDATES - 1)
        self.alter_trace(args, optimizer_updated=False, skipped_updates=1,
                         optimizer_updates=UPDATES - 1, ema_updates=UPDATES - 1)
        result = self.module().compare_runs(*args)
        self.assertFalse(result['comparable'])
        self.assertEqual(result['primary']['metrics']['attention'], args[2]['attention']['metrics'])
        self.assertIsNotNone(result['primary']['attention_minus_C'])
        self.assertEqual(result['initial_metrics'], args[1])

    def test_rejects_different_inputs_at_last_rank_last_attempt(self):
        for change in (dict(image_ids=[-1, -2]), dict(input_hw=[800, 800])):
            args = self.fixture()
            self.alter_trace(args, **change)
            with self.subTest(change=change):
                self.assertFalse(self.module().compare_runs(*args)['comparable'])

    def test_rejects_missing_epoch_and_keeps_other_observations(self):
        args = self.fixture()
        del args[3]['attention'][6]
        result = self.module().compare_runs(*args)
        self.assertFalse(result['comparable'])
        self.assertIsNone(result['epochs'][6]['metrics']['attention'])
        self.assertIsNotNone(result['epochs'][6]['metrics']['C'])
        self.assertEqual(result['primary']['completed_epochs'], 24)

    def test_primary_is_epoch24_while_best_uses_same_epoch_other_metrics(self):
        args = self.fixture()
        args[3]['attention'][4]['metrics']['coco_eval_bbox'] = [.9, .61, .62, .63] + [.4] * 8
        result = self.module().compare_runs(*args)
        self.assertTrue(result['comparable'], result['reasons'])
        self.assertEqual(result['primary_epoch'], 24)
        self.assertEqual(result['primary']['metrics']['attention'], args[3]['attention'][23]['metrics'])
        self.assertEqual(result['best']['attention']['completed_epochs'], 5)
        self.assertEqual(result['best']['attention']['metrics'], args[3]['attention'][4]['metrics'])
        self.assertEqual(result['best']['C']['completed_epochs'], 24)

    def test_rejects_final_status_metric_mismatch(self):
        args = self.fixture()
        args[2]['C']['metrics']['coco_eval_bbox'][0] += .1
        self.assertFalse(self.module().compare_runs(*args)['comparable'])

    def test_rejects_incorrect_budget_head_mode_and_amp_protocol(self):
        for target, group, key, value in (
            (0, None, 'epochs', 20), (0, None, 'groups_in_order', ['C', 'attention']),
            (0, None, 'amp_growth_interval', 9696),
            (2, 'attention', 'content_attention', False),
            (2, 'C', 'score_only_control', False), (2, 'C', 'content_spatial_mode', 'centered'),
            (2, 'attention', 'amp_growth_interval', 2000),
            (5, 'attention', 'training_scale', 640), (5, 'C', 'capacity_steps', 1),
            (5, 'C', 'total_batch_size', 8), (5, 'attention', 'diagnostics_passed', False),
            (5, 'attention', 'amp_growth_interval', 2000),
            (5, 'C', 'content_attention', True)):
            args = self.fixture()
            (args[target] if group is None else args[target][group])[key] = value
            with self.subTest(target=target, group=group, key=key):
                self.assertFalse(self.module().compare_runs(*args)['comparable'])

    def test_rejects_incomplete_trace_nonfinite_loss_gradient_and_missing_input(self):
        for change in (dict(loss=float('nan')), dict(grad_norm=float('inf')),
                       dict(nonfinite_gradients=['frontend.weight']), dict(attempt=7),
                       dict(optimizer_updated=False), dict(image_ids=None), dict(input_hw=None)):
            args = self.fixture()
            self.alter_trace(args, **change)
            with self.subTest(change=change):
                self.assertFalse(self.module().compare_runs(*args)['comparable'])
        args = self.fixture()
        args[4]['C'] = args[4]['C'][:7]
        self.assertFalse(self.module().compare_runs(*args)['comparable'])

    def test_invalid_metrics_do_not_hide_valid_metrics_from_other_arm(self):
        args = self.fixture()
        args[3]['attention'][3]['metrics']['coco_eval_bbox'][11] = float('nan')
        result = self.module().compare_runs(*args)
        self.assertFalse(result['comparable'])
        self.assertIsNone(result['epochs'][3]['metrics']['attention'])
        self.assertIsNotNone(result['epochs'][3]['metrics']['C'])
        json.dumps(result, allow_nan=False)

    def test_cli_writes_incomparable_report_when_traces_missing(self):
        args = self.fixture()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'manifest.json').write_text(json.dumps(args[0]))
            for group in GROUPS:
                directory = root / 'results' / group
                directory.mkdir(parents=True)
                (directory / 'initial_metrics.json').write_text(json.dumps(args[1][group]))
                (directory / 'status.json').write_text(json.dumps(args[2][group]))
                (directory / 'metrics.jsonl').write_text('\n'.join(map(json.dumps, args[3][group])))
                capacity = root / 'capacity' / group
                capacity.mkdir(parents=True)
                (capacity / 'status.json').write_text(json.dumps(args[5][group]))
            self.assertEqual(self.module().main(['--experiment-root', str(root)]), 4)
            report = json.loads((root / 'comparison.json').read_text())
            self.assertFalse(report['comparable'])
            self.assertEqual(report['primary']['metrics']['C'], args[2]['C']['metrics'])


if __name__ == '__main__':
    unittest.main()
