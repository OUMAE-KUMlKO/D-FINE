import json
import unittest

import torch

try:
    from tools.c_selection_diagnostic_stats import summarize_selection
except ModuleNotFoundError:
    summarize_selection = None


class SelectionDiagnosticStatsTests(unittest.TestCase):
    def summarize(self, *args):
        self.assertIsNotNone(summarize_selection, 'Selection diagnostic is not implemented')
        result = summarize_selection(*args)
        json.dumps(result, allow_nan=False)
        return result

    def test_duplicate_candidates_count_each_gt_once(self):
        gt = torch.tensor([[0., 0., .2, .2], [.8, .8, 1., 1.]])
        pool = torch.stack([gt[0], gt[0], gt[1]])
        selected = {'0': torch.tensor([0, 1]), '0.5': torch.tensor([0, 2]),
                    '1': torch.tensor([1, 2])}
        result = self.summarize(pool, selected, gt, torch.tensor([True, False]))
        self.assertEqual(result['gt_count'], {'all': 2, 'small': 1})
        self.assertEqual(result['pool']['covered']['0.5'], {'all': 2, 'small': 1})
        self.assertEqual(result['selections']['0']['covered']['0.5'], {'all': 1, 'small': 1})
        self.assertEqual(result['selections']['0']['max_iou_sum'], {'all': 1., 'small': 1.})
        self.assertEqual(result['selections']['1']['retained_native'], 1)
        self.assertEqual(result['selections']['1']['replaced_native'], 1)
        self.assertEqual(result['comparisons']['1']['vs_0']['0.5']['all'],
                         {'gained': 1, 'lost': 0, 'shared': 1, 'neither': 0})
        self.assertEqual(result['comparisons']['1']['vs_0']['0.5']['small'],
                         {'gained': 0, 'lost': 0, 'shared': 1, 'neither': 0})

    def test_coverage_loss_and_thresholds(self):
        gt = torch.tensor([[0., 0., .2, .2], [.8, .8, 1., 1.]])
        pool = torch.tensor([[0., 0., .2, .2], [.8, .8, 1., 1.],
                             [0., 0., .08, .2], [.4, .4, .5, .5]])
        selected = {'0': torch.tensor([0, 1]), '0.5': torch.tensor([2, 1]),
                    '1': torch.tensor([2, 3])}
        result = self.summarize(pool, selected, gt, torch.tensor([True, False]))
        self.assertEqual(result['selections']['1']['covered']['0.3'], {'all': 1, 'small': 1})
        self.assertEqual(result['selections']['1']['covered']['0.5'], {'all': 0, 'small': 0})
        self.assertAlmostEqual(result['selections']['1']['max_iou_sum']['small'], .4, places=6)
        self.assertEqual(result['selections']['1']['retained_native'], 0)
        self.assertEqual(result['selections']['1']['replaced_native'], 2)
        self.assertEqual(result['comparisons']['0.5']['vs_1']['0.3']['all'],
                         {'gained': 1, 'lost': 0, 'shared': 1, 'neither': 0})
        self.assertEqual(result['comparisons']['1']['vs_0']['0.5']['all'],
                         {'gained': 0, 'lost': 2, 'shared': 0, 'neither': 0})

    def test_empty_ground_truth_has_finite_zero_sums(self):
        pool = torch.tensor([[0., 0., .2, .2], [.8, .8, 1., 1.]])
        selected = {label: torch.tensor([0]) for label in ('0', '0.5', '1')}
        result = self.summarize(pool, selected, torch.empty(0, 4), torch.empty(0, dtype=torch.bool))
        self.assertEqual(result['gt_count'], {'all': 0, 'small': 0})
        self.assertEqual(result['pool']['max_iou_sum'], {'all': 0., 'small': 0.})
        self.assertEqual(result['selections']['1']['covered']['0.5'], {'all': 0, 'small': 0})
        self.assertEqual(result['comparisons']['0']['vs_1']['0.5']['all'],
                         {'gained': 0, 'lost': 0, 'shared': 0, 'neither': 0})


if __name__ == '__main__':
    unittest.main()
