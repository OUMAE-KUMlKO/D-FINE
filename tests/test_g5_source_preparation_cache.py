from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

from tests import test_g5_cache_diagnostic as fixture
from tools.g5_cache_diagnostic import G5CacheDiagnostic
from tools.g5_source_preparation_cache import G5SourcePreparationCache


@contextmanager
def setup_model():
    # The cache fixture uses a frozen archive. Exercise the working-tree head here.
    path = Path(__file__).resolve().parents[1] / 'src/zoo/dfine/strip_probability_head.py'
    spec = importlib.util.spec_from_file_location('src.zoo.dfine._source_cache_test_head', path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: module}):
        spec.loader.exec_module(module)
        with patch.object(fixture, 'StripProbabilityHead', module.StripProbabilityHead):
            with fixture.setup_model() as (model, inputs):
                yield module, model, inputs


class SourcePreparationCacheTests(unittest.TestCase):
    def test_helpers_keep_original_finite_mask_and_nonfinite_zeroing(self):
        with setup_model() as (module, _, _):
            feature = torch.tensor([1., 2., float('nan'), float('inf'), -float('inf'), -2.])
            feature = feature.reshape(2, 1, 1, 3)
            original = feature.clone()
            self.assertEqual(module._source_finite(feature).tolist(), [False, False])
            self.assertEqual(module._sanitize_source(feature).flatten().tolist(), [1., 2., 0., 0., 0., -2.])
            torch.testing.assert_close(feature, original, rtol=0, atol=0, equal_nan=True)

    def test_shared_evidence_preserves_all_outputs_and_rebuilds_each_forward(self):
        with setup_model() as (module, model, inputs), torch.inference_mode():
            feature, queries, boxes = inputs
            invalid = feature.clone()
            invalid.reshape(-1)[:2] = torch.tensor([float('nan'), float('inf')])
            helpers = module._source_finite, module._sanitize_source
            original_forward = model.forward
            with G5CacheDiagnostic(model, 'shared_evidence'):
                expected = [model(value, queries, boxes) for value in (feature, invalid)]
                with G5SourcePreparationCache(model) as cache:
                    actual = [model(value, queries, boxes) for value in (feature, invalid)]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertTrue(all(not row['input_valid'].any() for row in actual[1]))
            self.assertEqual(cache.report(), dict(forwards=2,
                source_finite=dict(calls=12, builds=2, hits=10),
                sanitize_source=dict(calls=12, builds=2, hits=10)))
            self.assertEqual((module._source_finite, module._sanitize_source), helpers)
            self.assertEqual(model.forward, original_forward)

    def test_different_storage_misses_and_exception_does_not_leak_entries(self):
        with setup_model() as (module, model, inputs), torch.no_grad():
            feature = inputs[0]
            other = feature + 1
            head = model.refiner.heads[-1]
            original = head.forward
            with patch.object(head, 'forward', lambda _, *args: original(other, *args)):
                expected = model(*inputs)
                with G5SourcePreparationCache(model) as cache:
                    with self.assertRaisesRegex(RuntimeError, 'deliberate forward failure'):
                        model.fail_after_first = True
                        model(*inputs)
                    model.fail_after_first = False
                    torch.testing.assert_close(model(*inputs), expected, rtol=0, atol=0)
                self.assertEqual(cache.report(), dict(forwards=2,
                    source_finite=dict(calls=7, builds=3, hits=4),
                    sanitize_source=dict(calls=7, builds=3, hits=4)))

    def test_training_and_grad_enabled_eval_bypass(self):
        with setup_model() as (_, model, inputs):
            with G5SourcePreparationCache(model) as cache:
                model(*inputs)
                with torch.no_grad():
                    model.train()
                    model(*inputs)
            self.assertEqual(cache.report(), dict(forwards=0,
                source_finite=dict(calls=0, builds=0, hits=0),
                sanitize_source=dict(calls=0, builds=0, hits=0)))


if __name__ == '__main__':
    unittest.main()
