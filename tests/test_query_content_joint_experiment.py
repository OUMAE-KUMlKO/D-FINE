"""A paired continuation must reproduce each own initial state and equal budgets."""
import copy
import importlib
import unittest


class JointExperimentTests(unittest.TestCase):
    def setUp(self):
        try:
            self.experiment = importlib.import_module('tools.prepare_query_content_joint_tune')
        except ModuleNotFoundError:
            self.experiment = None
        self.assertIsNotNone(self.experiment, 'Joint continuation comparison is missing')
        self.groups = ('c_frontend', 'c_frontend_content')
        self.manifest = dict(common_g5_initial_equal=True, expected_initial_metrics={
            name: dict(coco_eval_bbox=[.29 + index*.002]*12)
            for index, name in enumerate(self.groups)})
        self.initials = copy.deepcopy(self.manifest['expected_initial_metrics'])
        self.statuses = {name: dict(status='completed', mode='joint_tune',
            content_supervision='all', total_batch_size=16, completed_epochs=4,
            optimizer_updates=1616, attempted_updates=1616, skipped_updates=0,
            metrics=dict(coco_eval_bbox=[.30+index*.003]*12))
            for index, name in enumerate(self.groups)}
        self.records = {name: [dict(epoch=epoch, metrics=self.statuses[name]['metrics'])
                              for epoch in range(4)] for name in self.groups}

    def compare(self):
        return self.experiment.compare_runs(self.manifest, self.initials, self.statuses, self.records)

    def test_accepts_different_own_initials_and_reports_change_in_gap(self):
        result = self.compare()
        self.assertTrue(result['comparable'], result['reasons'])
        self.assertAlmostEqual(result['initial_content_vs_frontend']['AP'], .2)
        self.assertAlmostEqual(result['last_content_vs_frontend']['AP'], .3)
        self.assertAlmostEqual(result['change_in_content_advantage']['AP'], .1)

    def test_rejects_non_ap_initial_mismatch_and_unequal_budget(self):
        self.initials[self.groups[1]]['coco_eval_bbox'][3] += .001
        self.assertFalse(self.compare()['comparable'])
        self.initials = copy.deepcopy(self.manifest['expected_initial_metrics'])
        self.statuses[self.groups[0]]['optimizer_updates'] -= 1
        self.statuses[self.groups[0]]['attempted_updates'] -= 1
        self.assertFalse(self.compare()['comparable'])

    def test_rejects_skips_missing_epoch_nonfinite_or_different_g5(self):
        original = copy.deepcopy(self.statuses)
        self.statuses[self.groups[0]]['skipped_updates'] = 1
        self.assertFalse(self.compare()['comparable'])
        self.statuses = original
        self.records[self.groups[0]].pop()
        self.assertFalse(self.compare()['comparable'])
        self.records[self.groups[0]].append(dict(epoch=3, metrics=original[self.groups[0]]['metrics']))
        self.statuses[self.groups[1]]['metrics']['coco_eval_bbox'][4] = float('nan')
        self.assertFalse(self.compare()['comparable'])
        self.statuses[self.groups[1]]['metrics']['coco_eval_bbox'][4] = .303
        self.manifest['common_g5_initial_equal'] = False
        self.assertFalse(self.compare()['comparable'])


if __name__ == '__main__':
    unittest.main()
