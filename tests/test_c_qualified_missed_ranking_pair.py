import copy
import unittest

import torch

from tools.c_qualified_missed_ranking import qualified_missed_ranking_loss
from tools.train_c_qualified_missed_ranking_pair import ranking_logit_gradient


class RankingLogitInspectionTest(unittest.TestCase):
    def test_inspection_stops_at_logits_and_preserves_combined_parameter_gradient(self):
        torch.manual_seed(7)
        model = torch.nn.Linear(3, 2)
        reference = copy.deepcopy(model)
        inputs = torch.tensor([[[1., -2., .5], [-1., .4, 2.]]])
        pairs = {key: torch.tensor(value) for key, value in dict(
            batch_indices=[0], pos_pool_indices=[1], pos_labels=[0], neg_pool_indices=[0]).items()}
        logits = model(inputs)
        auxiliary = qualified_missed_ranking_loss(logits, pairs, 1.)
        report = ranking_logit_gradient(auxiliary, logits, pairs)
        self.assertGreater(report['norm'], 0.)
        self.assertTrue(report['pair_directions_valid'])
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        (logits.square().mean() + .1*auxiliary).backward()
        expected = reference(inputs)
        (expected.square().mean() + .1*qualified_missed_ranking_loss(expected, pairs, 1.)).backward()
        for actual, wanted in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, wanted.grad, rtol=0., atol=0.)

    def test_local_empty_pairs_allow_zero_auxiliary_gradient_and_original_loss_update(self):
        model = torch.nn.Linear(3, 2)
        logits = model(torch.ones(1, 2, 3))
        pairs = {key: torch.empty(0, dtype=torch.long) for key in
                 ('batch_indices', 'pos_pool_indices', 'pos_labels', 'neg_pool_indices')}
        auxiliary = qualified_missed_ranking_loss(logits, pairs, 1.)
        report = ranking_logit_gradient(auxiliary, logits, pairs)
        self.assertEqual(report['norm'], 0.)
        self.assertEqual(report['local_pairs'], 0)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        (logits.square().mean() + .1*auxiliary).backward()
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()))
        self.assertGreater(sum(float(parameter.grad.abs().sum()) for parameter in model.parameters()), 0.)


if __name__ == '__main__':
    unittest.main()
