import copy
import unittest
from unittest.mock import patch

import torch

from test_c_qualified_missed_ranking import ranking_case


def confirmation_case():
    gt = torch.tensor([[.2, .2, .1, .1], [.8, .8, .1, .1]])
    boxes = torch.tensor([.05, .95, .02, .02]).expand(1, 300, 4).clone()
    boxes[0, 20] = gt[1]
    logits = torch.full((1, 300, 10), -20.)
    logits[0, 20, 1] = 5.
    original = dict(pred_boxes=boxes, pred_logits=logits)
    probe = copy.deepcopy(original)
    probe['pred_boxes'][0, 5] = gt[0]
    probe['pred_logits'][0, 5, 0] = 6.
    pairs = {key: torch.tensor([value]) for key, value in dict(batch_indices=0, pos_pool_indices=317,
        pos_labels=0, neg_pool_indices=29, probe_slots=5, gt_indices=0).items()}
    return original, probe, [dict(boxes=gt, labels=torch.tensor([0, 1]))], pairs


class ConfirmedMissedRankingTest(unittest.TestCase):
    def test_single_pair_uses_actual_scores_for_both_sides_without_sampling(self):
        from tools.c_confirmed_missed_ranking import plan_single_probe, QualifiedSwapContext
        from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext as ExistingContext
        self.assertIs(QualifiedSwapContext, ExistingContext)
        pool, output, targets, indices = ranking_case()
        pool['selection_scores'] = pool['logits'].amax(-1).clone()
        pool['selection_scores'][0, 0] = -.4
        pool['selection_scores'][0, 7] = .15
        pool['selected_local'] = pool['selection_scores'].argsort(descending=True, stable=True)[:, :5]
        with patch('torch.nn.functional.grid_sample') as sampling:
            selected, pairs = plan_single_probe(pool, output, targets, indices)
        self.assertEqual(sampling.call_count, 0)
        self.assertEqual(selected.tolist(), [[9, 8, 0, 6, 2]])
        expected = dict(batch_indices=[0], pos_pool_indices=[0], pos_labels=[0], neg_pool_indices=[7],
                        probe_slots=[2], gt_indices=[0])
        self.assertEqual({key: value.tolist() for key, value in pairs.items()}, expected)
        self.assertFalse(any(value.requires_grad for value in pairs.values()))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable: CPU matching with CUDA probe tensors')
    def test_cpu_matching_indices_with_cuda_inputs(self):
        from tools.c_confirmed_missed_ranking import plan_single_probe
        pool, output, targets, indices = ranking_case()
        pool['selection_scores'] = pool['logits'].amax(-1)
        expected, expected_pairs = plan_single_probe(pool, output, targets, indices)
        selected, pairs = plan_single_probe({key: value.cuda() for key, value in pool.items()},
            {key: value.cuda() for key, value in output.items()},
            [{key: value.cuda() for key, value in target.items()} for target in targets], indices)
        self.assertTrue(torch.equal(selected.cpu(), expected))
        for key in expected_pairs:
            self.assertTrue(torch.equal(pairs[key].cpu(), expected_pairs[key]))

    def test_confirmation_requires_own_slot_not_another_query(self):
        from tools.c_confirmed_missed_ranking import confirm_probe_pairs
        original, probe, targets, pairs = confirmation_case()
        with patch('torch.nn.functional.grid_sample') as sampling:
            confirmed, stats = confirm_probe_pairs(original, probe, targets, pairs)
        self.assertEqual(sampling.call_count, 0)
        self.assertEqual(stats['confirmed_pairs'], 1)
        self.assertEqual(confirmed['probe_slots'].tolist(), [5])
        probe['pred_boxes'][0, 6] = probe['pred_boxes'][0, 5]
        probe['pred_logits'][0, 6, 0] = 6.
        probe['pred_boxes'][0, 5] = original['pred_boxes'][0, 5]
        confirmed, stats = confirm_probe_pairs(original, probe, targets, pairs)
        self.assertEqual(stats['own_geometry_pass'], 0)
        self.assertEqual(len(confirmed['batch_indices']), 0)

    def test_per_class_and_global_budgets_reject_correct_own_geometry(self):
        from tools.c_confirmed_missed_ranking import confirm_probe_pairs
        original, probe, targets, pairs = confirmation_case()
        pairs['probe_slots'][0] = 150
        logits = torch.full((1, 300, 10), -20.)
        logits[0, :100, 0] = torch.linspace(5., 4., 100)
        logits[0, 100:299, 1] = torch.linspace(3., 2., 199)
        logits[0, 20, 1] = 6.
        original['pred_logits'] = logits.clone()
        probe['pred_boxes'] = original['pred_boxes'].clone()
        probe['pred_boxes'][0, 150] = targets[0]['boxes'][0]
        for score in (3.5, 1.):
            probe['pred_logits'] = logits.clone()
            probe['pred_logits'][0, 150, 0] = score
            confirmed, stats = confirm_probe_pairs(original, probe, targets, pairs)
            self.assertEqual(stats['own_geometry_pass'], 1)
            self.assertEqual(stats['own_budget_pass'], 0)
            self.assertEqual(stats['old_gt_lost'], 0)
            self.assertEqual(len(confirmed['batch_indices']), 0)

    def test_losing_any_old_gt_rejects_an_otherwise_successful_probe(self):
        from tools.c_confirmed_missed_ranking import confirm_probe_pairs
        original, probe, targets, pairs = confirmation_case()
        probe['pred_boxes'][0, 20] = original['pred_boxes'][0, 0]
        confirmed, stats = confirm_probe_pairs(original, probe, targets, pairs)
        self.assertEqual(stats['own_detection_pass'], 1)
        self.assertEqual(stats['images_with_old_gt_loss'], 1)
        self.assertEqual(stats['old_gt_lost'], 1)
        self.assertEqual(stats['own_pass_but_old_loss'], 1)
        self.assertEqual(len(confirmed['batch_indices']), 0)

    def test_empty_pairs_are_preserved(self):
        from tools.c_confirmed_missed_ranking import confirm_probe_pairs
        original, probe, targets, pairs = confirmation_case()
        empty = {key: value[:0] for key, value in pairs.items()}
        confirmed, stats = confirm_probe_pairs(original, probe, targets, empty)
        self.assertTrue(all(value.numel() == 0 for value in confirmed.values()))
        self.assertTrue(all(value == 0 for value in stats.values()))


if __name__ == '__main__':
    unittest.main()
