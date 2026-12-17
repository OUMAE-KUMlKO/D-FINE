import unittest
from unittest.mock import patch

import torch

from tools.c_broader_swap_oracle import plan_broader_swaps


def fixture(padding=False):
    pool = dict(selected_local=torch.tensor([[0, 1, 2]]),
        logits=torch.tensor([[[3., 0.], [2., 0.], [1., 0.], [.9, .1], [.8, .2], [.7, .3]]]),
        boxes=torch.tensor([[[.1, .1, .05, .05], [.2, .2, .05, .05], [.3, .3, .05, .05],
                             [.4, .4, .05, .05], [.8, .8, .05, .05], [.9, .9, .05, .05]]]))
    target = dict(boxes=torch.tensor([[.4, .4, .05, .05], [.6, .6, .05, .05], [.7, .7, .05, .05]]),
                  labels=torch.tensor([0, 1, 1]))
    qualified = dict(slots=torch.tensor([2]), positive_pool=torch.tensor([3]),
                     negative_pool=torch.tensor([2]), gt_indices=torch.tensor([0]))
    if padding:
        qualified = {key:value[:0] for key,value in qualified.items()}
    selected = pool['selected_local'].clone()
    selected[0, qualified['slots']] = qualified['positive_pool']
    matching = [(torch.tensor([3, 4, 5]), torch.tensor([0, 1, 2]))]
    output = dict(pred_boxes=pool['boxes'][:, :3], pred_logits=pool['logits'][:, :3])
    return pool, output, [target], matching, selected, [qualified]


class BroaderOracleTest(unittest.TestCase):
    def test_preserves_qualified_then_adds_low_iou_wrong_class_candidates(self):
        pool, output, targets, matching, selected, records = fixture()
        with patch('tools.c_broader_swap_oracle.plan_qualified_swaps', return_value=(selected, records)), \
             patch('tools.c_broader_swap_oracle._final_coverage', return_value=(torch.zeros(3, dtype=torch.bool),
                                                                            torch.zeros(3, dtype=torch.bool))):
            result, swaps = plan_broader_swaps(pool, output, targets, matching, [False])
        self.assertEqual(result.tolist(), [[5, 4, 3]])
        self.assertEqual(swaps[0]['qualified'].tolist(), [True, False, False])
        self.assertEqual(swaps[0]['positive_pool'].tolist(), [3, 4, 5])
        self.assertEqual(swaps[0]['gt_indices'].tolist(), [0, 1, 2])
        self.assertEqual(swaps[0]['coarse_iou'][1:].tolist(), [0., 0.])
        self.assertEqual(swaps[0]['c_class_correct'].tolist(), [True, False, False])

    def test_coverage_contributors_protected_and_overflow_recorded(self):
        pool, output, targets, matching, selected, records = fixture()
        with patch('tools.c_broader_swap_oracle.plan_qualified_swaps', return_value=(selected, records)), \
             patch('tools.c_broader_swap_oracle._final_coverage', return_value=(torch.zeros(3, dtype=torch.bool),
                                                                            torch.tensor([True, False, False]))):
            result, swaps = plan_broader_swaps(pool, output, targets, matching, [False])
        self.assertEqual(result.tolist(), [[0, 4, 3]])
        self.assertEqual(swaps[0]['potential_extra_count'], 2)
        self.assertEqual(swaps[0]['dropped_extra_count'], 1)

    def test_padding_has_no_exchanges(self):
        pool, output, targets, matching, selected, records = fixture(padding=True)
        with patch('tools.c_broader_swap_oracle.plan_qualified_swaps', return_value=(selected, records)), \
             patch('tools.c_broader_swap_oracle._final_coverage', return_value=(torch.zeros(3, dtype=torch.bool),
                                                                            torch.zeros(3, dtype=torch.bool))):
            result, swaps = plan_broader_swaps(pool, output, targets, matching, [True])
        self.assertTrue(torch.equal(result, pool['selected_local']))
        self.assertEqual(swaps[0]['slots'].numel(), 0)
        self.assertEqual(swaps[0]['potential_extra_count'], 0)


if __name__ == '__main__':
    unittest.main()
