"""Matched-budget preparation and comparison for ordered boundary evidence."""
from copy import deepcopy
import importlib
from pathlib import Path
import unittest

import torch


class SpatialExperimentTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(Path('tools/prepare_query_content_spatial.py').is_file(),
                        'Spatial experiment preparation is not implemented')
        self.module = importlib.import_module('tools.prepare_query_content_spatial')

    def test_configs_differ_only_in_representation_and_output(self):
        base = dict(epochs=20, seed=0, train_dataloader=dict(total_batch_size=16),
                    HGNetv2=dict(pretrained=False),
                    DFINEBoundaryScore=dict(use_query_content=True, content_query_conditioned=True,
                        detach_content_evidence=False, query_conditioned=False),
                    optimizer=dict(lr=2.5e-5))
        original = deepcopy(base)
        groups = self.module.build_group_configs(base, Path('/tmp/spatial'))
        a, b = [deepcopy(groups[g]) for g in self.module.GROUPS]
        self.assertEqual(a['epochs'], 3)
        self.assertEqual(a['train_dataloader']['total_batch_size'], 16)
        self.assertEqual(a['DFINEBoundaryScore'].pop('content_spatial_mode'), 'mean')
        self.assertEqual(b['DFINEBoundaryScore'].pop('content_spatial_mode'), 'centered')
        self.assertNotEqual(a.pop('output_dir'), b.pop('output_dir'))
        self.assertEqual(a, b)
        self.assertEqual(base, original)

    def test_common_checkpoint_adds_only_zero_projection_and_retains_origin(self):
        state = {'backbone.weight': torch.arange(6.).reshape(2, 3),
                 'frontend.content_head.input_projection.weight': torch.ones(32, 384),
                 'frontend.content_head.output_projection.weight': torch.ones(256, 32)}
        checkpoint = dict(epoch=19, ema=dict(module=state), metrics=dict(coco_eval_bbox=[.3]*12))
        result = self.module.build_initial_checkpoint(checkpoint, Path('/tmp/source.pth'), 1)
        key = 'frontend.content_head.spatial_projection.weight'
        self.assertEqual(set(result['ema']['module']), set(state) | {key})
        self.assertNotIn(key, state)
        self.assertEqual(result['ema']['module'][key].shape, (32, 1152))
        self.assertEqual(result['ema']['module'][key].count_nonzero().item(), 0)
        for name, value in state.items():
            self.assertTrue(torch.equal(value, result['ema']['module'][name]))
        self.assertEqual(result['metrics'], checkpoint['metrics'])
        self.assertEqual(result['epoch'], 19)
        self.assertEqual(result['source_training_skipped_updates'], 1)
        self.assertEqual(result['source_checkpoint'], '/tmp/source.pth')
        with self.assertRaises(ValueError):
            self.module.build_initial_checkpoint(result, Path('/tmp/source.pth'), 1)

    def fixture(self):
        manifest = dict(seed=0, epochs=3, primary_epoch=3, updates_per_epoch=404,
                        expected_updates_per_group=1212, common_initial_state_equal=True,
                        expected_initial_metrics=dict(coco_eval_bbox=[.3]*12))
        initials, statuses, records, traces = {}, {}, {}, {}
        for group, mode in zip(self.module.GROUPS, ('mean', 'centered')):
            initials[group] = dict(coco_eval_bbox=[.3]*12)
            records[group] = []
            gain = .001 if mode == 'mean' else .002
            for epoch in range(3):
                records[group].append(dict(epoch=epoch, completed_epochs=epoch+1,
                    actual_updates=404, skipped_updates=0, total_actual_updates=404*(epoch+1),
                    total_skipped_updates=0, attempted_updates=404*(epoch+1),
                    ema_updates=404*(epoch+1), fixed_state_unchanged=True,
                    g5_state_unchanged=False, metrics=dict(coco_eval_bbox=[.3+gain*(epoch+1)]*12)))
            statuses[group] = dict(status='completed', mode='g5_pair', g5_update='trainable',
                content_supervision='all', completed_epochs=3, total_batch_size=16,
                optimizer_updates=1212, attempted_updates=1212, ema_updates=1212, skipped_updates=0,
                amp_init_scale=256, bn_policy='eval_both', gradient_scope='native_all_parameters',
                fixed_state_unchanged=True, g5_state_unchanged=False, multi_seed_repeat=True,
                training_seed=0, planned_epochs=3, content_spatial_mode=mode,
                metrics=records[group][-1]['metrics'])
            traces[group] = [[dict(rank=rank, epoch=i//404, step=i%404, attempt=i+1,
                image_ids=[rank, i], input_hw=[640, 640], optimizer_updated=True,
                optimizer_updates=i+1, ema_updates=i+1, skipped_updates=0,
                nonfinite_gradients=[], grad_norm=1., loss=10.) for i in range(1212)] for rank in range(8)]
        return manifest, initials, statuses, records, traces

    def test_comparison_uses_three_fixed_epochs_and_matching_initial_state(self):
        result = self.module.compare_runs(*self.fixture())
        self.assertTrue(result['comparable'], result['reasons'])
        self.assertEqual(result['primary_epoch'], 3)
        self.assertEqual(len(result['epochs']), 3)
        self.assertAlmostEqual(result['initial_spatial_minus_mean']['AP'], 0.)
        self.assertAlmostEqual(result['epochs'][2]['spatial_minus_mean']['AP'], .3)
        self.assertAlmostEqual(result['epochs'][2]['own_initial_to_epoch']['spatial_adapter']['AP'], .6)

    def test_comparison_rejects_wrong_initial_budget_mode_or_data(self):
        for failure in ('initial', 'skip', 'missing_epoch', 'mode', 'data'):
            with self.subTest(failure=failure):
                args = self.fixture()
                _, initials, statuses, records, traces = args
                if failure == 'initial': initials['spatial_adapter']['coco_eval_bbox'][2] += .001
                if failure == 'skip': statuses['mean_adapter']['skipped_updates'] = 1
                if failure == 'missing_epoch': records['mean_adapter'].pop()
                if failure == 'mode': statuses['spatial_adapter']['content_spatial_mode'] = 'mean'
                if failure == 'data': traces['spatial_adapter'][7][-1]['image_ids'] = [-1]
                self.assertFalse(self.module.compare_runs(*args)['comparable'])


if __name__ == '__main__':
    unittest.main()
