"""The supervision comparison requires matched C initialization and frozen budgets."""
import copy
import unittest

from tools.prepare_query_content_supervision_run import compare_supervision


class ContentSupervisionComparisonTest(unittest.TestCase):
    def inputs(self):
        initial = {'coco_eval_bbox': [.297, .498, .295, .204] + [0.] * 8}
        initials = {name: copy.deepcopy(initial) for name in ('all_losses_control', 'normal_only')}
        statuses = {name: dict(status='completed', mode='frozen', optimizer_updates=300,
                               attempted_updates=300, skipped_updates=0, total_batch_size=16,
                               disabled_max_metric_deviation=0., content_supervision=supervision,
                               metrics=copy.deepcopy(initial))
                    for name, supervision in [('all_losses_control', 'all'), ('normal_only', 'normal_only')]}
        return initials, statuses

    def test_signal_requires_improvement_over_both_c_and_all_loss_control(self):
        initials, statuses = self.inputs()
        result = compare_supervision(initials, statuses)
        self.assertTrue(result['comparable'])
        self.assertFalse(result['signal_for_followup'])
        statuses['normal_only']['metrics']['coco_eval_bbox'][3] += .001
        result = compare_supervision(initials, statuses)
        self.assertTrue(result['signal_for_followup'])
        self.assertAlmostEqual(result['normal_vs_all']['APs'], .1)
        statuses['normal_only']['metrics']['coco_eval_bbox'][0] -= .001
        self.assertFalse(compare_supervision(initials, statuses)['signal_for_followup'])

    def test_mismatched_initialization_or_update_budget_is_not_comparable(self):
        initials, statuses = self.inputs()
        initials['normal_only']['coco_eval_bbox'][0] += .01
        self.assertFalse(compare_supervision(initials, statuses)['comparable'])
        initials, statuses = self.inputs()
        statuses['normal_only']['optimizer_updates'] = 299
        self.assertFalse(compare_supervision(initials, statuses)['comparable'])

    def test_wrong_objective_or_changed_frozen_c_is_rejected(self):
        initials, statuses = self.inputs()
        statuses['normal_only']['content_supervision'] = 'all'
        self.assertFalse(compare_supervision(initials, statuses)['comparable'])
        initials, statuses = self.inputs()
        statuses['normal_only']['disabled_max_metric_deviation'] = .01
        self.assertFalse(compare_supervision(initials, statuses)['comparable'])


if __name__ == '__main__':
    unittest.main()
