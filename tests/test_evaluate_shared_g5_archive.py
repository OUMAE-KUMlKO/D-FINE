import importlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
import sys
import tempfile
import unittest
from unittest import mock


class SharedArchiveEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.evaluate_shared_g5_archive'),
                             'The isolated archive evaluation entry is missing')
        self.entry = importlib.import_module('tools.evaluate_shared_g5_archive')

    def test_metric_tolerance_uses_normalized_values_and_reports_all_twelve(self):
        expected = [.303292] * 12
        actual = expected.copy()
        actual[7] += .5e-6
        report = self.entry.compare_metrics(actual, expected)
        self.assertTrue(report['passed'])
        self.assertEqual(report['metrics'], actual)
        self.assertEqual(report['expected_metrics'], expected)
        self.assertAlmostEqual(report['max_abs_diff'], .5e-6)
        self.assertEqual(report['metric_tolerance'], 1e-6)
        actual[7] += 1e-6
        self.assertFalse(self.entry.compare_metrics(actual, expected)['passed'])

    def test_rejects_incomplete_or_nonfinite_metrics(self):
        for values in ([.3] * 11, [.3] * 11 + [float('nan')], [.3] * 11 + [float('inf')]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.entry.compare_metrics(values, [.3] * 12)
            with self.assertRaises(ValueError):
                self.entry.compare_metrics([.3] * 12, values)

    def test_spec_explicitly_requires_shared_ema_and_resolves_before_loader_chdir(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'source').mkdir()
            path = root / 'model.json'
            spec = dict(source='source', config='configs/archive.yml', checkpoint='weights.pth',
                        component='ema.module', cache_mode='shared_evidence', expected_metrics=[.3] * 12)
            path.write_text(json.dumps(spec))
            loaded = self.entry.read_spec(path)
            self.assertEqual(loaded['source'], str(root / 'source'))
            self.assertEqual(loaded['config'], str(root / 'source/configs/archive.yml'))
            self.assertEqual(loaded['checkpoint'], str(root / 'source/weights.pth'))
            for key, value in (('component', 'model'), ('cache_mode', 'baseline')):
                path.write_text(json.dumps(dict(spec, **{key: value})))
                with self.assertRaises(ValueError):
                    self.entry.read_spec(path)

    def test_frozen_import_rejects_preloaded_module_from_another_source(self):
        module = ModuleType('archive_module_probe')
        module.__file__ = '/tmp/other_source/archive_module_probe.py'
        with mock.patch.dict(sys.modules, {'archive_module_probe': module}):
            with self.assertRaisesRegex(RuntimeError, 'frozen source'):
                self.entry.frozen_module('archive_module_probe', Path('/tmp/selected_source'))


if __name__ == '__main__':
    unittest.main()
