"""Equal per-epoch budgets and honest three-seed summaries."""
from copy import deepcopy
import importlib
import unittest


class MultiSeedExperimentTests(unittest.TestCase):
    def setUp(self):
        try:
            self.module = importlib.import_module('tools.prepare_g5_multiseed')
        except ModuleNotFoundError:
            self.module = None
        self.assertIsNotNone(self.module, 'The three-seed experiment entry is missing')
        self.metric = lambda value: {'coco_eval_bbox': [value] * 12}
        self.initials = {'C': self.metric(.29), 'B': self.metric(.292)}
        self.manifest = dict(epochs=3, seeds=[0, 1, 2], updates_per_epoch=404,
            common_g5_initial_equal={'0': True}, expected_initial_metrics={'0': deepcopy(self.initials)})
        self.statuses, self.records, self.traces = {}, {}, {}
        for group in ('C', 'B'):
            self.records[group] = []
            for epoch in range(3):
                self.records[group].append(dict(epoch=epoch, completed_epochs=epoch+1,
                    metrics=self.metric(.293 + epoch*.001 + (group == 'B')*.001),
                    actual_updates=404, skipped_updates=0, total_actual_updates=404*(epoch+1),
                    total_skipped_updates=0, attempted_updates=404*(epoch+1), ema_updates=404*(epoch+1),
                    fixed_state_unchanged=True, g5_state_unchanged=False))
            self.statuses[group] = dict(status='completed', mode='g5_pair', g5_update='trainable',
                content_supervision='all', completed_epochs=3, total_batch_size=16,
                optimizer_updates=1212, attempted_updates=1212, ema_updates=1212, skipped_updates=0,
                amp_init_scale=512, bn_policy='eval_both', gradient_scope='native_all_parameters',
                fixed_state_unchanged=True, g5_state_unchanged=False, multi_seed_repeat=True,
                training_seed=0, planned_epochs=3, metrics=self.records[group][-1]['metrics'])
            if group == 'C':
                self.statuses[group].update(score_only_control=True, content_head_lr=None)
            self.traces[group] = [[dict(rank=rank, epoch=i//404, step=i%404, attempt=i+1,
                image_ids=[rank, i], input_hw=[640, 640], optimizer_updated=True,
                optimizer_updates=i+1, ema_updates=i+1, skipped_updates=0,
                nonfinite_gradients=[], grad_norm=1., loss=10.) for i in range(1212)] for rank in range(8)]

    def compare(self):
        return self.module.compare_seed(self.manifest, 0, self.initials, self.statuses, self.records, self.traces)

    def test_accepts_three_complete_epochs_and_reports_fixed_epoch_gaps(self):
        result = self.compare()
        self.assertTrue(result['comparable'], result['reasons'])
        self.assertEqual(len(result['epochs']), 3)
        self.assertAlmostEqual(result['initial_B_minus_C']['AP'], .2)
        self.assertAlmostEqual(result['epochs'][2]['B_minus_C']['AP'], .1)
        self.assertAlmostEqual(result['epochs'][2]['change_in_B_advantage']['AP'], -.1)

    def test_rejects_skip_incomplete_or_inconsistent_epoch_records(self):
        original = deepcopy(self.records)
        self.records['C'][1]['skipped_updates'] = 1
        self.assertFalse(self.compare()['comparable'])
        self.records = deepcopy(original)
        self.records['B'].pop(1)
        self.assertFalse(self.compare()['comparable'])
        self.records = deepcopy(original)
        self.statuses['C']['optimizer_updates'] = 1211
        self.assertFalse(self.compare()['comparable'])

    def test_rejects_wrong_seed_data_order_state_and_nonfinite_metrics(self):
        self.statuses['B']['training_seed'] = 1
        self.assertFalse(self.compare()['comparable'])
        self.statuses['B']['training_seed'] = 0
        self.traces['C'][7][808]['image_ids'] = [-1]
        self.assertFalse(self.compare()['comparable'])
        self.traces['C'][7][808]['image_ids'] = [7, 808]
        self.records['C'][2]['metrics']['coco_eval_bbox'][3] = float('nan')
        self.assertFalse(self.compare()['comparable'])

    def test_summary_requires_all_seeds_and_uses_paired_sample_standard_deviation(self):
        valid = self.compare()
        reports = {str(seed): deepcopy(valid) for seed in range(3)}
        for seed, gain in enumerate((-.1, .1, .3)):
            reports[str(seed)]['seed'] = seed
            for epoch in reports[str(seed)]['epochs']:
                epoch['B_minus_C'] = dict(AP=gain, AP50=gain, AP75=gain, APs=gain,
                                          APm=gain, APl=gain, all_12=[gain]*12)
        result = self.module.summarize(reports)
        self.assertTrue(result['comparable'])
        self.assertAlmostEqual(result['epochs'][2]['mean_B_minus_C']['AP'], .1)
        self.assertAlmostEqual(result['epochs'][2]['sample_std_B_minus_C']['AP'], .2)
        self.assertEqual(result['epochs'][2]['positive_seed_counts']['AP'], 2)
        reports['2']['comparable'] = False
        self.assertFalse(self.module.summarize(reports)['comparable'])
        del reports['2']
        self.assertFalse(self.module.summarize(reports)['comparable'])


if __name__ == '__main__':
    unittest.main()
