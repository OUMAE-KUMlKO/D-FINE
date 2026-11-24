"""Frozen-G5 paired experiments must use fresh, explicit and comparable state."""
import copy
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

try:
    experiment = importlib.import_module('tools.prepare_frozen_g5_frontend_run')
except ModuleNotFoundError:
    experiment = None

GROUPS = ('c_frontend', 'c_frontend_content')
EXTRAS = (
    'tools/prepare_frozen_g5_frontend_run.py', 'tools/preflight_frozen_g5_frontend.py',
    'slurm_files/run_frozen_g5_frontend.slurm', 'tests/test_frozen_g5_experiment.py',
    'tests/test_shared_query_evidence.py', 'tests/test_frozen_g5_training.py',
    'docs/query_improve_research/frozen_g5_frontend_joint_plan_20261120.md',
)


class FrozenG5ExperimentTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(experiment, 'Frozen-G5 experiment preparer is not implemented')

    def inputs(self):
        initial = {'coco_eval_bbox': [.24, .44, .22, .18] + [.1] * 8}
        initials = {name: copy.deepcopy(initial) for name in GROUPS}
        statuses = {
            name: dict(status='completed', mode='frontend_joint', completed_epochs=5,
                       optimizer_updates=2020, attempted_updates=2020, skipped_updates=0,
                       total_batch_size=16, content_supervision='all', frozen_g5_unchanged=True,
                       metrics=copy.deepcopy(initial))
            for name in GROUPS
        }
        records = {name: [dict(epoch=epoch, metrics=copy.deepcopy(initial)) for epoch in range(5)]
                   for name in GROUPS}
        return initials, statuses, records

    def test_configs_set_every_fresh_flag_and_preserve_augmentation(self):
        base = dict(epochs=4, resume='old', tuning='old', HGNetv2=dict(pretrained=True),
                    DFINEBoundaryScore=dict(use_query_content=True, query_conditioned=True,
                                           content_query_conditioned=True, selection_penalty=1.),
                    train_dataloader=dict(total_batch_size=32, dataset={'transforms': ['original']},
                                          collate_fn={'scales': [480, 640, 800]}))
        original = copy.deepcopy(base)
        configs = experiment.build_group_configs(base, Path('/tmp/frozen-g5-test'))
        normalized = []
        for name, enabled in zip(GROUPS, (False, True)):
            config = copy.deepcopy(configs[name])
            self.assertEqual(config.pop('output_dir'), f'/tmp/frozen-g5-test/results/{name}')
            head = config['DFINEBoundaryScore']
            self.assertIs(head.pop('use_query_content'), enabled)
            self.assertIs(head.pop('content_query_conditioned'), enabled)
            self.assertIs(head.pop('detach_content_evidence'), not enabled)
            self.assertIs(head['query_conditioned'], False)
            self.assertEqual(head['selection_penalty'], 0.)
            self.assertEqual(config['epochs'], 5)
            self.assertEqual(config['train_dataloader']['total_batch_size'], 16)
            self.assertEqual(config['train_dataloader']['collate_fn'], base['train_dataloader']['collate_fn'])
            self.assertEqual(config['train_dataloader']['dataset'], base['train_dataloader']['dataset'])
            self.assertFalse(config['HGNetv2']['pretrained'])
            self.assertIsNone(config['resume'])
            self.assertIsNone(config['tuning'])
            normalized.append(config)
        self.assertEqual(normalized[0], normalized[1])
        self.assertEqual(base, original)

    def test_prepare_writes_explicit_aliases_and_pure_g5_manifest(self):
        self._prepare_and_check(seed=0)

    def test_prepare_seed_one_updates_data_and_model_seed(self):
        self._prepare_and_check(seed=1)

    def _prepare_and_check(self, seed):
        base = dict(DFINEBoundaryScore=dict(query_conditioned=False, selection_penalty=0.),
                    train_dataloader=dict(total_batch_size=16), HGNetv2=dict(pretrained=False))

        def prepare_base(output):
            configs = output / 'source/configs'
            configs.mkdir(parents=True)
            for name in ('c_control', 'query_content'):
                (configs / f'{name}.yml').write_text(yaml.safe_dump(base))
            (output / 'manifest.json').write_text(json.dumps(dict(
                overlay=['src/zoo/dfine/boundary_score.py'], checkpoint='/old/c/best.pth',
                initialization='old C EMA', frozen_updates=300, paired_epochs=4,
                paired_condition='old C recovery', expected_initial_ap=.297,
                capacity_steps=2, capacity_image_size=800,
                diagnostic_batch_size=1, diagnostic_image_size=640)))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'repo'
            checkpoint = Path(directory) / 'g5.pth'
            checkpoint.touch()
            for relative in EXTRAS:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('fixture')
            output = Path(directory) / 'experiment'
            with patch('tools.prepare_query_content_run.prepare', side_effect=prepare_base), \
                    patch.object(experiment, 'ROOT', root), patch.object(experiment, 'CHECKPOINT', checkpoint):
                experiment.prepare(output, **({'seed': seed} if seed else {}))
            configs = {name: yaml.safe_load((output / f'source/configs/{name}.yml').read_text())
                       for name in GROUPS + ('c_control', 'query_content')}
            for alias, group in zip(('c_control', 'query_content'), GROUPS):
                expected = copy.deepcopy(configs[group])
                expected['output_dir'] = str(output / 'results' / alias)
                self.assertEqual(configs[alias], expected)
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(manifest['checkpoint'], str(checkpoint))
            self.assertEqual(manifest['checkpoint_weights'], 'ema.module')
            self.assertEqual(manifest['epochs_per_group'], 5)
            self.assertEqual(manifest['groups_in_order'], list(GROUPS))
            self.assertEqual(manifest['seed'], seed)
            self.assertEqual(manifest['model_init_seed'], seed)
            self.assertEqual(manifest['initialization'], 'specified G5 EMA only; freshly initialized frontend and content head; fresh optimizer/scaler/EMA')
            self.assertEqual(manifest['preflight']['control_config'], 'configs/c_frontend.yml')
            self.assertEqual(manifest['preflight']['image_size'], 800)
            self.assertEqual(manifest['preflight']['batch_size'], 2)
            self.assertEqual(manifest['preflight']['amp_updates'], 3)
            for key in ('frozen_updates', 'paired_epochs', 'paired_condition', 'expected_initial_ap',
                        'capacity_steps', 'capacity_image_size', 'diagnostic_batch_size', 'diagnostic_image_size'):
                self.assertNotIn(key, manifest)
            for relative in EXTRAS:
                self.assertIn(relative, manifest['overlay'])
                self.assertTrue((output / 'source' / relative).is_file())

    def test_slurm_passes_manifest_seed_to_preflight_and_training(self):
        script = (Path(__file__).resolve().parents[1] /
                  'slurm_files/run_frozen_g5_frontend.slurm').read_text()
        self.assertIn('["seed"]', script)
        self.assertEqual(script.count('--seed "$RUN_SEED"'), 2)
        self.assertIn('PYTHONHASHSEED="$RUN_SEED"', script)

    def test_ablation_gate_allows_only_audited_positive_content_effect(self):
        report = dict(passed=True, enabled_matches_checkpoint=True,
                      all_selected_indices_equal=True, all_reference_boxes_equal=True,
                      all_candidate_logits_equal=True,
                      enabled_minus_disabled=dict(AP=.1, AP50=.2, AP75=.1, APs=.05))
        self.assertTrue(experiment.ablation_gate(report)['run_seed_repeat'])
        for key in ('passed', 'enabled_matches_checkpoint', 'all_selected_indices_equal',
                    'all_reference_boxes_equal', 'all_candidate_logits_equal'):
            with self.subTest(key=key):
                changed = copy.deepcopy(report)
                changed[key] = False
                self.assertFalse(experiment.ablation_gate(changed)['run_seed_repeat'])
        for values in (dict(AP=0), dict(AP=-.1), dict(AP75=0, APs=0),
                       dict(AP50=float('nan')), dict(AP75=None)):
            with self.subTest(values=values):
                changed = copy.deepcopy(report)
                changed['enabled_minus_disabled'].update(values)
                decision = experiment.ablation_gate(changed)
                self.assertFalse(decision['run_seed_repeat'])
                json.dumps(decision, allow_nan=False)

    def test_comparison_reports_last_and_best_ema_against_actual_initials(self):
        initials, statuses, records = self.inputs()
        statuses[GROUPS[0]]['metrics']['coco_eval_bbox'][0] += .002
        statuses[GROUPS[1]]['metrics']['coco_eval_bbox'][0] += .005
        for name in GROUPS:
            records[name][-1]['metrics'] = copy.deepcopy(statuses[name]['metrics'])
        records[GROUPS[1]][2]['metrics']['coco_eval_bbox'][0] += .008
        result = experiment.compare_runs(initials, statuses, records)
        self.assertTrue(result['comparable'])
        self.assertEqual(result['initial_metrics'], initials)
        self.assertEqual(result['last_metrics'][GROUPS[0]], statuses[GROUPS[0]]['metrics'])
        self.assertEqual(result['best_ema'][GROUPS[1]]['epoch'], 2)
        self.assertAlmostEqual(result['last_vs_initial'][GROUPS[1]]['AP'], .5)
        self.assertAlmostEqual(result['best_ema_vs_initial'][GROUPS[1]]['AP'], .8)
        self.assertAlmostEqual(result['last_content_vs_frontend']['AP'], .3)
        self.assertAlmostEqual(result['best_ema_content_vs_frontend']['AP'], .6)
        self.assertEqual(len(result['last_content_vs_frontend']['all_12']), 12)

    def test_comparison_rejects_incomplete_or_unmatched_protocol(self):
        changes = dict(status='training', mode='paired', completed_epochs=4, optimizer_updates=2019,
                       attempted_updates=2021, skipped_updates=1, total_batch_size=8,
                       content_supervision='normal_only', frozen_g5_unchanged=False)
        for name in GROUPS:
            for field, value in changes.items():
                with self.subTest(group=name, field=field):
                    initials, statuses, records = self.inputs()
                    statuses[name][field] = value
                    self.assertFalse(experiment.compare_runs(initials, statuses, records)['comparable'])
        initials, statuses, records = self.inputs()
        for status in statuses.values():
            status.update(optimizer_updates=0, attempted_updates=0)
        self.assertFalse(experiment.compare_runs(initials, statuses, records)['comparable'])

    def test_all_initial_metrics_must_agree_and_every_metric_vector_must_be_finite(self):
        initials, statuses, records = self.inputs()
        initials[GROUPS[1]]['coco_eval_bbox'][-1] += .001
        self.assertFalse(experiment.compare_runs(initials, statuses, records)['comparable'])
        for name in GROUPS:
            for phase in ('initial', 'last', 'epoch'):
                for invalid in ([0.] * 11, [0.] * 13, [0.] * 11 + [float('nan')],
                                [0.] * 11 + [float('inf')]):
                    with self.subTest(group=name, phase=phase, invalid=invalid):
                        initials, statuses, records = self.inputs()
                        target = {'initial': initials[name], 'last': statuses[name]['metrics'],
                                  'epoch': records[name][1]['metrics']}[phase]
                        target['coco_eval_bbox'] = invalid
                        self.assertFalse(experiment.compare_runs(initials, statuses, records)['comparable'])

    def test_best_ema_requires_all_five_epoch_records(self):
        initials, statuses, records = self.inputs()
        records[GROUPS[1]].pop()
        self.assertFalse(experiment.compare_runs(initials, statuses, records)['comparable'])


if __name__ == '__main__':
    unittest.main()
