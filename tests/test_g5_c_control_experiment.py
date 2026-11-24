"""C must receive the same extra budget before comparing it with trained B."""
import copy
import importlib
import unittest


class CControlExperimentTests(unittest.TestCase):
    def setUp(self):
        try:
            self.module = importlib.import_module('tools.prepare_g5_c_control')
        except ModuleNotFoundError:
            self.module = None
        self.assertIsNotNone(self.module, 'The C control experiment comparison is missing')
        metrics = lambda x: {'coco_eval_bbox': [x] * 12}
        self.manifest = dict(common_g5_initial_equal=True, seed=2, epochs=1,
            expected_updates=404, expected_initial_metrics={'C': metrics(.29), 'B': metrics(.292)})
        self.initials = copy.deepcopy(self.manifest['expected_initial_metrics'])
        self.statuses, self.traces = {}, {}
        for group, final in (('C', .293), ('B', .294)):
            self.statuses[group] = dict(status='completed', mode='g5_pair', g5_update='trainable',
                content_supervision='all', completed_epochs=1, total_batch_size=16,
                optimizer_updates=404, attempted_updates=404, ema_updates=404, skipped_updates=0,
                amp_init_scale=512, bn_policy='eval_both', gradient_scope='native_all_parameters',
                fixed_state_unchanged=True, g5_state_unchanged=False, metrics=metrics(final))
            if group == 'C':
                self.statuses[group].update(score_only_control=True, content_head_lr=None)
            self.traces[group] = [[dict(rank=rank, step=step, image_ids=[rank, step], input_hw=[640, 640],
                optimizer_updated=True, optimizer_updates=step+1, ema_updates=step+1,
                skipped_updates=0, nonfinite_gradients=[], grad_norm=1., loss=10.)
                for step in range(404)] for rank in range(8)]

    def compare(self):
        return self.module.compare_runs(self.manifest, self.initials, self.statuses, self.traces)

    def test_content_config_becomes_a_constructible_score_only_frontend(self):
        from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd
        self.assertTrue(hasattr(self.module, 'make_c_config'))
        original = {'DFINEBoundaryScore': {'use_query_content': True,
                                           'content_query_conditioned': True}, 'output_dir': 'B'}
        config = self.module.make_c_config(original, 'C')
        frontend = BoundaryScoreFrontEnd(**config['DFINEBoundaryScore'])
        self.assertIsNone(frontend.content_head)
        self.assertFalse(frontend.content_enabled)
        self.assertEqual(config['output_dir'], 'C')
        self.assertTrue(original['DFINEBoundaryScore']['use_query_content'])
        self.assertTrue(original['DFINEBoundaryScore']['content_query_conditioned'])

    def test_reports_final_method_gap_and_change_from_different_initials(self):
        result = self.compare()
        self.assertTrue(result['comparable'], result['reasons'])
        self.assertAlmostEqual(result['initial_B_minus_C']['AP'], .2)
        self.assertAlmostEqual(result['final_B_minus_C']['AP'], .1)
        self.assertAlmostEqual(result['change_in_B_advantage']['AP'], -.1)
        self.assertAlmostEqual(result['own_initial_to_final']['C']['AP'], .3)
        self.assertAlmostEqual(result['own_initial_to_final']['B']['AP'], .2)

    def test_rejects_skip_wrong_budget_and_non_ap_initial_mismatch(self):
        for key, bad in (('skipped_updates', 1), ('optimizer_updates', 403), ('ema_updates', 403)):
            old = self.statuses['C'][key]
            self.statuses['C'][key] = bad
            self.assertFalse(self.compare()['comparable'])
            self.statuses['C'][key] = old
        self.initials['C']['coco_eval_bbox'][3] += .001
        self.assertFalse(self.compare()['comparable'])

    def test_rejects_wrong_model_shared_state_or_nonfinite_metrics(self):
        self.statuses['C']['score_only_control'] = False
        self.assertFalse(self.compare()['comparable'])
        self.statuses['C']['score_only_control'] = True
        self.manifest['common_g5_initial_equal'] = False
        self.assertFalse(self.compare()['comparable'])
        self.manifest['common_g5_initial_equal'] = True
        self.statuses['C']['metrics']['coco_eval_bbox'][5] = float('nan')
        self.assertFalse(self.compare()['comparable'])

    def test_rejects_different_data_nonfinite_gradients_and_fixed_state_drift(self):
        row = self.traces['C'][7][90]
        row['input_hw'] = [800, 800]
        self.assertFalse(self.compare()['comparable'])
        row['input_hw'] = [640, 640]
        row['nonfinite_gradients'] = [{'name': 'decoder.bias'}]
        self.assertFalse(self.compare()['comparable'])
        row['nonfinite_gradients'] = []
        self.statuses['B']['fixed_state_unchanged'] = False
        self.assertFalse(self.compare()['comparable'])


if __name__ == '__main__':
    unittest.main()
