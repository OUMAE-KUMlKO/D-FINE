"""Independent spatial residual starts from the same EMA and a fixed paired budget."""
from copy import deepcopy
import importlib
from pathlib import Path
import unittest

import torch


class SpatialResidualExperimentTests(unittest.TestCase):
    def module(self):
        return importlib.import_module('tools.prepare_query_spatial_residual')

    def test_configs_change_only_residual_switch_and_output(self):
        base = dict(epochs=3, train_dataloader=dict(total_batch_size=16),
                    DFINEBoundaryScore=dict(use_query_content=True, content_query_conditioned=True,
                        detach_content_evidence=False, query_conditioned=False, content_spatial_mode='centered'))
        before = deepcopy(base)
        configs = self.module().build_group_configs(base, Path('/tmp/residual'))
        a, b = [deepcopy(configs[g]) for g in ('control', 'residual')]
        self.assertFalse(a['DFINEBoundaryScore'].pop('content_spatial_residual'))
        self.assertTrue(b['DFINEBoundaryScore'].pop('content_spatial_residual'))
        self.assertNotEqual(a.pop('output_dir'), b.pop('output_dir'))
        self.assertEqual(a, b)
        self.assertEqual(base, before)

    def test_expanded_ema_keeps_trained_ws_and_only_adds_zero_output(self):
        module = self.module()
        state = {'frontend.content_head.spatial_projection.weight': torch.full((32,1152), .1),
                 'frontend.content_head.output_projection.weight': torch.randn(256,32),
                 'backbone.weight': torch.randn(2)}
        checkpoint = dict(epoch=2, ema=dict(module=state), metrics={'coco_eval_bbox': [.3]*12})
        expanded = module.build_initial_checkpoint(checkpoint, Path('/tmp/source.pth'))
        new = expanded['ema']['module']
        self.assertEqual(set(new)-set(state), {module.RESIDUAL_KEY})
        self.assertEqual(tuple(new[module.RESIDUAL_KEY].shape), (256,32))
        self.assertEqual(new[module.RESIDUAL_KEY].count_nonzero(), 0)
        for key in state:
            torch.testing.assert_close(new[key], state[key], rtol=0, atol=0)
        self.assertNotIn('optimizer', expanded)
        bad = deepcopy(checkpoint)
        bad['ema']['module']['frontend.content_head.spatial_projection.weight'].zero_()
        with self.assertRaises(ValueError):
            module.build_initial_checkpoint(bad, Path('/tmp/source.pth'))

    def fixture(self):
        metrics = {'coco_eval_bbox': [.3]*12}
        manifest = dict(seed=0, epochs=3, primary_epoch=3, expected_updates_per_group=1212,
                        shared_initial_tensors_equal=True, new_projection_zero=True,
                        expected_initial_metrics=metrics)
        initials, statuses, records, traces = {}, {}, {}, {}
        for group in ('control', 'residual'):
            initials[group] = deepcopy(metrics)
            statuses[group] = dict(status='completed', mode='g5_pair', g5_update='trainable',
                content_supervision='all', completed_epochs=3, total_batch_size=16,
                optimizer_updates=1212, attempted_updates=1212, ema_updates=1212, skipped_updates=0,
                amp_init_scale=256, bn_policy='eval_both', gradient_scope='native_all_parameters',
                fixed_state_unchanged=True, g5_state_unchanged=False, multi_seed_repeat=True,
                training_seed=0, planned_epochs=3, content_spatial_mode='centered',
                content_spatial_residual=group=='residual', metrics=deepcopy(metrics))
            records[group] = [dict(epoch=i, completed_epochs=i+1, metrics=deepcopy(metrics),
                actual_updates=404, skipped_updates=0, total_actual_updates=404*(i+1),
                total_skipped_updates=0, attempted_updates=404*(i+1), ema_updates=404*(i+1),
                fixed_state_unchanged=True, g5_state_unchanged=False) for i in range(3)]
            traces[group] = [[dict(rank=rank, epoch=i//404, step=i%404, attempt=i+1,
                optimizer_updated=True, optimizer_updates=i+1, ema_updates=i+1, skipped_updates=0,
                nonfinite_gradients=[], loss=1., grad_norm=.2, image_ids=[i], input_hw=[640,640])
                for i in range(1212)] for rank in range(8)]
        return manifest, initials, statuses, records, traces

    def test_compare_accepts_same_protocol_and_rejects_skip_or_different_inputs(self):
        module = self.module()
        args = self.fixture()
        self.assertTrue(module.compare_runs(*args)['comparable'])
        for problem in ('skip', 'input', 'mode', 'initial'):
            bad = deepcopy(args)
            if problem == 'skip': bad[2]['residual']['skipped_updates'] = 1
            elif problem == 'input': bad[4]['residual'][0][10]['image_ids'] = [-1]
            elif problem == 'mode': bad[2]['residual']['content_spatial_residual'] = False
            else: bad[1]['residual']['coco_eval_bbox'][0] = .4
            with self.subTest(problem=problem):
                self.assertFalse(module.compare_runs(*bad)['comparable'])


if __name__ == '__main__':
    unittest.main()
