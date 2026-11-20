"""Matched frozen-C probes isolate the content head conditioning switch."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from tools.prepare_query_conditioned_content_run import (
    GROUPS, build_group_configs, compare_conditioning, prepare,
)


class QueryConditionedExperimentTest(unittest.TestCase):
    def inputs(self):
        initial = {'coco_eval_bbox': [.297, .498, .295, .204] + [0.] * 8}
        initials = {name: copy.deepcopy(initial) for name in GROUPS}
        statuses = {
            name: dict(status='completed', mode='frozen', optimizer_updates=300,
                       attempted_updates=300, skipped_updates=0, total_batch_size=16,
                       disabled_max_metric_deviation=0., content_supervision='all',
                       metrics=copy.deepcopy(initial))
            for name in GROUPS
        }
        return initials, statuses

    def test_configs_differ_only_by_conditioning_and_output(self):
        base = dict(DFINEBoundaryScore=dict(use_query_content=True, query_conditioned=False,
                                           selection_penalty=0.),
                    train_dataloader=dict(total_batch_size=16), output_dir='old')
        original = copy.deepcopy(base)
        configs = build_group_configs(base, Path('/tmp/conditioned-experiment'))
        normalized = []
        for name, conditioned in zip(GROUPS, (False, True)):
            config = copy.deepcopy(configs[name])
            self.assertEqual(config.pop('output_dir'), f'/tmp/conditioned-experiment/results/{name}')
            head = config['DFINEBoundaryScore']
            self.assertIs(head.pop('content_query_conditioned'), conditioned)
            self.assertIs(head['use_query_content'], True)
            self.assertIs(head['query_conditioned'], False)
            self.assertEqual(config['train_dataloader']['total_batch_size'], 16)
            normalized.append(config)
        self.assertEqual(normalized[0], normalized[1])
        self.assertEqual(base, original)

    def test_prepare_explicitly_disables_conditioning_in_original_c_control(self):
        control = dict(DFINEBoundaryScore=dict(use_query_content=False, query_conditioned=False,
                                              selection_penalty=0.),
                       train_dataloader=dict(total_batch_size=16), output_dir='original-c-output')

        def prepare_base(output):
            configs = output / 'source/configs'
            configs.mkdir(parents=True)
            (configs / 'c_control.yml').write_text(yaml.safe_dump(control))
            content = copy.deepcopy(control)
            content['DFINEBoundaryScore']['use_query_content'] = True
            (configs / 'query_content.yml').write_text(yaml.safe_dump(content))
            (output / 'manifest.json').write_text(json.dumps({'overlay': []}))

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'experiment'
            with patch('tools.prepare_query_content_run.prepare', side_effect=prepare_base):
                prepare(output)
            written = yaml.safe_load((output / 'source/configs/c_control.yml').read_text())
        self.assertIs(written['DFINEBoundaryScore'].pop('content_query_conditioned', None), False)
        self.assertEqual(written, control)

    def test_signal_requires_improvement_over_c_and_unconditioned(self):
        initials, statuses = self.inputs()
        result = compare_conditioning(initials, statuses)
        self.assertTrue(result['comparable'])
        self.assertFalse(result['signal_for_followup'])
        statuses['conditioned']['metrics']['coco_eval_bbox'][3] += .001
        result = compare_conditioning(initials, statuses)
        self.assertTrue(result['signal_for_followup'])
        self.assertAlmostEqual(result['conditioned_vs_c']['APs'], .1)
        self.assertAlmostEqual(result['conditioned_vs_unconditioned']['APs'], .1)
        self.assertEqual(result['unconditioned_vs_c']['APs'], 0.)
        statuses['unconditioned']['metrics']['coco_eval_bbox'][3] += .002
        self.assertFalse(compare_conditioning(initials, statuses)['signal_for_followup'])

    def test_ap_must_not_decline_against_either_reference(self):
        for control_ap, conditioned_ap in ((.297, .296), (.299, .298)):
            with self.subTest(control_ap=control_ap, conditioned_ap=conditioned_ap):
                initials, statuses = self.inputs()
                statuses['unconditioned']['metrics']['coco_eval_bbox'][0] = control_ap
                statuses['conditioned']['metrics']['coco_eval_bbox'][0] = conditioned_ap
                statuses['conditioned']['metrics']['coco_eval_bbox'][2] += .01
                result = compare_conditioning(initials, statuses)
                self.assertTrue(result['comparable'])
                self.assertFalse(result['signal_for_followup'])

    def test_completed_protocol_is_required_for_both_groups(self):
        changes = dict(status='training', mode='paired', optimizer_updates=299,
                       attempted_updates=301, skipped_updates=1, total_batch_size=8,
                       content_supervision='normal_only')
        for name in GROUPS:
            for field, value in changes.items():
                with self.subTest(group=name, field=field):
                    initials, statuses = self.inputs()
                    statuses[name][field] = value
                    result = compare_conditioning(initials, statuses)
                    self.assertFalse(result['comparable'])
                    self.assertFalse(result['signal_for_followup'])

    def test_all_twelve_initial_metrics_and_disabled_recovery_must_match(self):
        initials, statuses = self.inputs()
        initials['conditioned']['coco_eval_bbox'][-1] += .001
        self.assertFalse(compare_conditioning(initials, statuses)['comparable'])
        for name in GROUPS:
            for deviation in (1.1e-5, -1., float('nan'), float('inf')):
                with self.subTest(group=name, deviation=deviation):
                    initials, statuses = self.inputs()
                    statuses[name]['disabled_max_metric_deviation'] = deviation
                    self.assertFalse(compare_conditioning(initials, statuses)['comparable'])
        initials, statuses = self.inputs()
        statuses['conditioned']['disabled_max_metric_deviation'] = 1e-5
        self.assertTrue(compare_conditioning(initials, statuses)['comparable'])

    def test_all_metric_vectors_require_twelve_finite_values(self):
        for name in GROUPS:
            for phase in ('initial', 'final'):
                for invalid in ([0.] * 11, [0.] * 13, [0.] * 11 + [float('nan')],
                                [0.] * 11 + [float('inf')]):
                    with self.subTest(group=name, phase=phase, invalid=invalid):
                        initials, statuses = self.inputs()
                        target = initials[name] if phase == 'initial' else statuses[name]['metrics']
                        target['coco_eval_bbox'] = invalid
                        self.assertFalse(compare_conditioning(initials, statuses)['comparable'])


if __name__ == '__main__':
    unittest.main()
