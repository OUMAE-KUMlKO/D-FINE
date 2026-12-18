import unittest
from unittest.mock import patch

import torch

from tools.c_level_query_prior import admission_pool, level_c_with_admission, load_query_prior


class AdmissionTest(unittest.TestCase):
    def setUp(self):
        self.raw = torch.arange(5 * 4 * 3 * 2).float().reshape(1, 5, -1)
        self.pool = dict(
            logits=torch.tensor([[[3., 2.], [2., 0.], [1.9, 0.], [1., .8], [0., -.5]]]),
            base_logits=torch.tensor([[[3., 2.], [1., 0.], [3., 0.], [1., .5], [2., -.2]]]),
            selected_local=torch.tensor([[0, 1]]),
            boxes=torch.ones(1, 5, 4),
            ids=torch.arange(5)[None],
            selected_boundary_evidence=self.raw[:, :2].reshape(1, 2, 4, 3, 2),
        )

    def test_change_members_at_original_cutoff(self):
        old = self.pool['logits'].clone()
        new = admission_pool(self.pool, self.raw, torch.tensor([.1, 0., 0., 0., 0., 0.]))
        self.assertTrue(torch.equal(old, self.pool['logits']))
        self.assertEqual(new['selected_local'].tolist(), [[0, 2]])
        self.assertAlmostEqual(float(new['logits'][0, 2, 0]), 2., places=6)
        self.assertTrue(torch.equal(new['selected_boundary_evidence'].flatten(2), self.raw[:, [0, 2]]))
        self.assertIs(new['base_logits'], self.pool['base_logits'])
        self.assertTrue(torch.equal(old.argmax(2), new['logits'].argmax(2)))

    def test_zero_correction_preserves_original_pool_and_ties(self):
        self.pool['logits'][0, 2, 0] = 2.
        new = admission_pool(self.pool, self.raw, torch.zeros(6))
        for key, value in self.pool.items():
            self.assertTrue(torch.equal(new[key], value))

    @patch('tools.c_level_query_prior.query_prior')
    @patch('tools.c_level_query_prior.level_c_selection')
    def test_independent_coefficient_sources(self, selection, ranking):
        model = torch.nn.Linear(1, 1).eval()
        w1 = load_query_prior('cpu', source='W1')
        e86 = load_query_prior('cpu')
        self.assertFalse(torch.equal(w1, e86))
        for post in ('W1', 'E86'):
            with level_c_with_admission(model, admission_prior='W1', ranking_prior=post):
                prepare = selection.call_args.kwargs['prepare_pool']
                actual = prepare(self.pool, self.raw)
                expected = admission_pool(self.pool, self.raw, w1)
                self.assertTrue(torch.equal(actual['logits'], expected['logits']))
                self.assertTrue(torch.equal(ranking.call_args.args[1], w1 if post == 'W1' else e86))
        with self.assertRaises(ValueError):
            load_query_prior('cpu', source='missing')
