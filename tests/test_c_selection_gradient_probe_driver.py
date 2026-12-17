import unittest

from tools.diagnose_c_selection_gradient_probe import direction_statistics


class SelectionGradientSummaryTest(unittest.TestCase):
    def test_majority_worsening_does_not_look_better_than_constant_baseline(self):
        stats = direction_statistics([1., 1., 1., 1.], [1., 2., 3., -1.])
        self.assertEqual(stats['sign_agreement_nonzero_observation'], .75)
        self.assertEqual(stats['majority_direction_accuracy'], .75)
        self.assertEqual(stats['always_predict_worsening_accuracy'], .75)
        self.assertEqual(stats['balanced_direction_accuracy'], .5)
        self.assertIsNone(stats['pearson_correlation'])

    def test_empty_zero_and_opposite_directions_have_explicit_denominators(self):
        empty = direction_statistics([], [])
        self.assertEqual(empty['count'], 0)
        self.assertIsNone(empty['cosine_similarity'])
        opposite = direction_statistics([-1., 1., 0.], [1., -1., 0.])
        self.assertEqual(opposite['observed_zero'], 1)
        self.assertEqual(opposite['nonzero_observation_count'], 2)
        self.assertEqual(opposite['sign_agreement_nonzero_observation'], 0.)
        self.assertAlmostEqual(opposite['cosine_similarity'], -1.)
        self.assertAlmostEqual(opposite['pearson_correlation'], -1.)


if __name__ == '__main__':
    unittest.main()
