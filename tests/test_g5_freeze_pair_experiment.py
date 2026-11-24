"""Acceptance of the one-epoch same-checkpoint G5 update intervention."""
import copy
import importlib
import unittest


class FreezePairExperimentTests(unittest.TestCase):
    def setUp(self):
        try:
            self.experiment = importlib.import_module('tools.prepare_g5_freeze_pair')
        except ModuleNotFoundError:
            self.experiment = None
        self.assertIsNotNone(self.experiment, 'The paired experiment acceptance is missing')
        self.metrics = lambda value: {'coco_eval_bbox': [value] * 12}
        self.manifest = {'checkpoint': '/same/b.pth', 'seed': 2, 'epochs_per_group': 1,
                         'expected_updates_per_group': 404, 'expected_initial_metrics': self.metrics(.30)}
        self.initials = {g: self.metrics(.30) for g in ('frozen', 'trainable')}
        self.statuses, self.traces, self.ablations = {}, {}, {}
        for group, on, off in (('frozen', .304, .301), ('trainable', .305, .304)):
            self.statuses[group] = dict(status='completed', mode='g5_pair', g5_update=group,
                content_supervision='all', completed_epochs=1, total_batch_size=16,
                optimizer_updates=404, attempted_updates=404, ema_updates=404, skipped_updates=0,
                amp_init_scale=512, bn_policy='eval_both', gradient_scope='native_all_parameters',
                fixed_state_unchanged=True, g5_state_unchanged=group == 'frozen', metrics=self.metrics(on))
            self.traces[group] = [[dict(rank=rank, step=step, image_ids=[rank, step], input_hw=[640, 640],
                optimizer_updated=True, optimizer_updates=step+1, ema_updates=step+1,
                skipped_updates=0, nonfinite_gradients=[], grad_norm=1., loss=10.)
                for step in range(404)] for rank in range(8)]
            self.ablations[group] = self.ablation(on, off)
        self.initial_ablation = self.ablation(.30, .298)

    def ablation(self, on, off):
        return dict(passed=True, enabled_matches_checkpoint=True, all_selected_indices_equal=True,
            all_reference_boxes_equal=True, all_candidate_logits_equal=True, unique_images=548,
            enabled_metrics=self.metrics(on), disabled_metrics=self.metrics(off))

    def compare(self):
        return self.experiment.compare_runs(self.manifest, self.initials, self.statuses,
                                           self.traces, self.ablations, self.initial_ablation)

    def test_reports_same_start_gain_change_separately_from_absolute_ap(self):
        result = self.compare()
        self.assertTrue(result['comparable'], result['reasons'])
        self.assertAlmostEqual(result['initial_content_gain']['AP'], .2)
        self.assertAlmostEqual(result['groups']['frozen']['content_gain_change']['AP'], .1)
        self.assertAlmostEqual(result['groups']['trainable']['content_gain_change']['AP'], -.1)
        self.assertAlmostEqual(result['trainable_minus_frozen']['enabled_metrics']['AP'], .1)
        self.assertAlmostEqual(result['trainable_minus_frozen']['content_gain_change']['AP'], -.2)

    def test_rejects_skip_and_non_ap_initial_metric_mismatch(self):
        self.statuses['frozen']['skipped_updates'] = 1
        self.assertFalse(self.compare()['comparable'])
        self.statuses['frozen']['skipped_updates'] = 0
        self.initials['trainable']['coco_eval_bbox'][3] += .001
        self.assertFalse(self.compare()['comparable'])

    def test_rejects_state_or_inference_audit_failure(self):
        for group, key in (('frozen', 'g5_state_unchanged'), ('trainable', 'fixed_state_unchanged')):
            with self.subTest(group=group, key=key):
                original = self.statuses[group][key]
                self.statuses[group][key] = not original
                self.assertFalse(self.compare()['comparable'])
                self.statuses[group][key] = original
        self.ablations['trainable']['all_selected_indices_equal'] = False
        self.assertFalse(self.compare()['comparable'])

    def test_rejects_mismatched_data_and_nonfinite_gradient(self):
        row = self.traces['trainable'][7][90]
        original = copy.deepcopy(row)
        row['image_ids'] = [999]
        self.assertFalse(self.compare()['comparable'])
        row.update(original)
        row['input_hw'] = [800, 800]
        self.assertFalse(self.compare()['comparable'])
        row.update(original)
        row['nonfinite_gradients'] = [{'name': 'decoder.bias'}]
        self.assertFalse(self.compare()['comparable'])


if __name__ == '__main__':
    unittest.main()
