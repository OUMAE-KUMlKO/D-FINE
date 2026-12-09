import importlib
import importlib.util
import unittest


class CacheEvaluationTests(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.evaluate_g5_cache_diagnostic'))
        return importlib.import_module('tools.evaluate_g5_cache_diagnostic')

    def test_baseline_mismatch_stops_before_interventions(self):
        module = self.module()
        calls = []
        def evaluate(mode):
            calls.append(mode)
            return [0.3] * 12, {}
        with self.assertRaisesRegex(RuntimeError, 'reproduction'):
            module.evaluate_modes(evaluate, [0.31] * 12)
        self.assertEqual(calls, ['baseline'])

    def test_reports_paired_metric_points_and_order(self):
        module = self.module()
        values = {'baseline': .30, 'fixed_grid': .29, 'shared_evidence': .27}
        calls = []
        def evaluate(mode):
            calls.append(mode)
            return [values[mode]] * 12, {'mode': mode}
        report = module.evaluate_modes(evaluate, [.30] * 12)
        self.assertEqual(calls, ['baseline', 'fixed_grid', 'shared_evidence'])
        self.assertEqual(report['max_reproduction_deviation'], 0.)
        self.assertAlmostEqual(report['fixed_grid_minus_baseline_points']['AP'], -1.)
        self.assertAlmostEqual(report['shared_evidence_minus_fixed_grid_points']['AP'], -2.)
        self.assertAlmostEqual(report['shared_evidence_minus_baseline_points']['AP'], -3.)


if __name__ == '__main__':
    unittest.main()
