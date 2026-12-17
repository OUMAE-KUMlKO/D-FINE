from types import SimpleNamespace
import unittest

import torch

from tools.evaluate_c_local_action_replay import selection_statistics, residual_statistics, check_frontend


class LocalActionReplayDriverTest(unittest.TestCase):
    def test_rank_removal_and_centered_residual_ignore_shared_score_shift(self):
        original = torch.arange(300)
        actual = original.clone()
        actual[torch.tensor([0, 149, 249, 299])] = torch.arange(300, 304)
        stats = selection_statistics(original, actual)
        self.assertEqual(stats['removed_source_ranks'], [1, 150, 250, 300])
        self.assertEqual([stats[f'removed_top{k}'] for k in (100, 200, 250)], [1, 2, 3])
        self.assertEqual((stats['removed_count'], stats['added_count']), (4, 4))
        residual = torch.tensor([-1., 0., 1.], dtype=torch.float64)
        before = residual_statistics(residual, torch.zeros_like(residual))
        after = residual_statistics(residual+20., torch.zeros_like(residual))
        self.assertEqual(after['mean']-before['mean'], 20.)
        self.assertEqual(before['centered_std'], after['centered_std'])
        self.assertEqual(before['range'], after['range'])

    def test_local_action_keeps_all_retained_tuple_values_exact(self):
        selected = torch.arange(300)[None]
        actual = selected.clone()
        actual[0, -1] = 301
        pool = dict(selected_local=selected, selected_boundary_evidence=torch.zeros(1, 300, 4, 3, 32),
                    logits=torch.zeros(1, 1200, 10), boxes=torch.zeros(1, 1200, 4))
        original = dict(content=torch.zeros(1, 300, 256), boxes_unact=torch.zeros(1, 300, 4), pool=pool,
                        enc_logits=pool['logits'], enc_boxes=pool['boxes'])
        output = dict(original, content=original['content'].clone(), boxes_unact=original['boxes_unact'].clone(),
                      pool=dict(pool, selected_local=actual))
        context = SimpleNamespace(mode='local', original_output=original, source_selected=selected,
                                  actual_selected=actual, retained_tuple_exact=True,
                                  retained_count=torch.tensor([299]))
        check_frontend(context, output)
        output['content'][0, 0, 0] = 1.
        with self.assertRaisesRegex(RuntimeError, 'retained content'):
            check_frontend(context, output)


if __name__ == '__main__':
    unittest.main()
