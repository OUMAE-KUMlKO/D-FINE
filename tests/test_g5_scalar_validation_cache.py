"""CPU equivalence and lifetime checks for per-forward scalar validation."""

from contextlib import contextmanager
import importlib
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

from tests import test_shared_g5_inference_fastpath as fixture
from tools.g5_cache_diagnostic import G5CacheDiagnostic
from tools.g5_wide_band import WideBandEvidence
from tools.shared_g5_inference_fastpath import SharedG5InferenceFastpath


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def setup_model():
    # Load working-tree modules explicitly; the shared fixture may use an archive.
    modules = {}
    for name, filename in (('prediction', 'pred_strip_head.py'),
                           ('head', 'strip_probability_head.py')):
        spec = importlib.util.spec_from_file_location(
            'src.zoo.dfine._scalar_cache_test_' + name,
            ROOT / 'src/zoo/dfine' / filename,
        )
        modules[name] = importlib.util.module_from_spec(spec)
    prediction, head = modules['prediction'], modules['head']
    with patch.dict(sys.modules, {
        prediction.__name__: prediction, head.__name__: head,
        'src.zoo.dfine.pred_strip_head': prediction,
    }):
        prediction.__spec__.loader.exec_module(prediction)
        head.__spec__.loader.exec_module(head)
        with patch.object(fixture, 'StripProbabilityHead', head.StripProbabilityHead):
            torch.manual_seed(19)
            yield prediction, fixture.SixHeads().eval(), fixture.inputs()


class ScalarValidationTests(unittest.TestCase):
    def test_exact_scalar_truth_cases(self):
        with setup_model() as (module, _, _):
            self.assertTrue(hasattr(module, '_distribution_scalar_valid'),
                            'Scalar validation helper is not extracted')
            cases = [
                ([0.5], [4.0], True), ([0.5], [-4.0], True),
                ([-0.5, 0.25], [4.0], True), ([], [4.0], False),
                ([0.5], [], False), ([0.5], [4.0, 4.0], False),
                ([0.5], [0.0], False), ([0.5], [-0.0], False),
            ]
            for value in (float('nan'), float('inf'), -float('inf')):
                cases.extend([([value], [4.0], False),
                              ([0.5, value], [4.0], False),
                              ([0.5], [value], False)])
            for up, scale, expected in cases:
                with self.subTest(up=up, scale=scale):
                    self.assertIs(module._distribution_scalar_valid(
                        torch.tensor(up), torch.tensor(scale)), expected)
            # The size guards must short-circuit before any finite reductions.
            with patch.object(torch, 'isfinite', side_effect=AssertionError('not short-circuited')):
                self.assertFalse(module._distribution_scalar_valid(torch.empty(0), torch.ones(1)))
                self.assertFalse(module._distribution_scalar_valid(torch.ones(1), torch.ones(2)))


class ScalarValidationCacheTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT / 'tools/g5_scalar_validation_cache.py').is_file(),
                        'G5 scalar-validation cache is not implemented')
        self.Cache = importlib.import_module(
            'tools.g5_scalar_validation_cache').G5ScalarValidationCache

    def test_six_real_geometry_calls_keep_current_logits_and_refs(self):
        with setup_model() as (module, model, _), torch.no_grad():
            distributions = []
            for index in range(6):
                distribution = {
                    'pred_corners': torch.arange(60).reshape(3, 20).float() * (index + 1),
                    'ref_points': torch.tensor([[0.5, 0.5, 0.3, 0.2]]).repeat(3, 1),
                    'up': model.up, 'reg_scale': model.reg_scale,
                }
                if index == 1:
                    distribution['pred_corners'][0, 0] = float('nan')
                elif index == 2:
                    distribution['pred_corners'][1, 0] = float('inf')
                elif index == 3:
                    distribution['ref_points'][2, 2] = 0
                elif index == 4:
                    distribution['ref_points'][0, 0] = float('inf')
                elif index == 5:
                    distribution['ref_points'] = distribution['ref_points'][:0]
                    distribution['pred_corners'] = distribution['pred_corners'][:0]
                distributions.append(distribution)
            model.forward = lambda: [module.PredictionStripHead._distribution_geometry(
                row, len(row['ref_points']), torch.device('cpu')) for row in distributions]
            expected = model()
            with self.Cache(model) as cache:
                actual = model()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual([row[2].tolist() for row in actual], [
                [True, True, True], [False, True, True], [True, False, True],
                [True, True, False], [False, True, True], [],
            ])
            self.assertEqual(cache.report(), dict(forwards=1,
                scalar_valid=dict(calls=6, builds=1, cache_hits=5, bypasses=0)))

    def test_stack_preserves_outputs_integer_conversion_and_fresh_forwards(self):
        with setup_model() as (module, model, data):
            model.reg_scale = torch.nn.Parameter(torch.tensor([4]), requires_grad=False)
            original_helper, original_forward = module._distribution_scalar_valid, model.forward
            with WideBandEvidence(model, 1, image_size=(64, 64)), \
                    G5CacheDiagnostic(model, 'shared_evidence'), \
                    SharedG5InferenceFastpath(model):
                outer_forward = model.forward
                with torch.inference_mode():
                    expected = model(*data)
                with self.Cache(model) as cache, torch.inference_mode():
                    actual, second = model(*data), model(*data)
                self.assertIs(model.forward, outer_forward)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(second, expected, rtol=0, atol=0)
            self.assertEqual(cache.report(), dict(forwards=2,
                scalar_valid=dict(calls=12, builds=2, cache_hits=10, bypasses=0)))
            self.assertIs(module._distribution_scalar_valid, original_helper)
            self.assertEqual(model.forward, original_forward)
            self.assertNotIn('forward', vars(model))
            report = cache.report()
            report['scalar_valid']['builds'] = -1
            self.assertEqual(cache.report()['scalar_valid']['builds'], 2)

    def test_views_replacements_and_inplace_versions_invalidate(self):
        with setup_model() as (module, model, _), torch.no_grad():
            up, scale = torch.tensor([0.5, float('nan')]), torch.tensor([4.0])

            def forward():
                validate = module._distribution_scalar_valid
                results = [validate(up[:1], scale), validate(up[:1].detach(), scale),
                           validate(up[1:], scale), validate(up[:1].clone(), scale)]
                scale.zero_()
                results.append(validate(up[:1], scale))
                scale.fill_(-4)
                results.append(validate(up[:1], scale))
                up[0] = float('inf')
                results.append(validate(up[:1], scale))
                up[0] = 0.5
                results.append(validate(up[:1], scale))
                return results

            model.forward = forward
            with self.Cache(model) as cache:
                self.assertEqual(model(), [True, True, False, True, False, True, False, True])
            self.assertEqual(cache.report()['scalar_valid'],
                             dict(calls=8, builds=7, cache_hits=1, bypasses=0))

    def test_shape_stride_and_false_result_are_cached_independently(self):
        with setup_model() as (module, model, _), torch.no_grad():
            values, scale = torch.tensor([0.5, float('inf'), 0.25]), torch.ones(1)
            arguments = [(values[:1], scale), (values, scale),
                         (values[::2], scale), (values[:0], scale),
                         (values[:0], scale)]
            model.forward = lambda: [module._distribution_scalar_valid(*args) for args in arguments]
            with self.Cache(model) as cache:
                self.assertEqual(model(), [True, False, True, False, False])
            self.assertEqual(cache.report()['scalar_valid'],
                             dict(calls=5, builds=4, cache_hits=1, bypasses=0))

    def test_exception_clears_entries_and_restores_helper_and_forward(self):
        with setup_model() as (module, model, data), torch.no_grad():
            original_helper, original_forward = module._distribution_scalar_valid, model.forward
            with self.Cache(model) as cache:
                model.fail_after_first = True
                with self.assertRaisesRegex(RuntimeError, 'deliberate failure'):
                    model(*data)
                model.fail_after_first = False
                model(*data)
            self.assertEqual(cache.report(), dict(forwards=2,
                scalar_valid=dict(calls=7, builds=2, cache_hits=5, bypasses=0)))
            self.assertIs(module._distribution_scalar_valid, original_helper)
            self.assertEqual(model.forward, original_forward)
            with self.assertRaisesRegex(RuntimeError, 'deliberate failure'):
                with self.Cache(model):
                    model.fail_after_first = True
                    model(*data)
            self.assertIs(module._distribution_scalar_valid, original_helper)
            self.assertEqual(model.forward, original_forward)

    def test_grad_training_and_inference_tensors_bypass(self):
        with setup_model() as (module, model, _):
            up, scale = torch.tensor([0.5]), torch.tensor([4.0])
            model.forward = lambda: [module._distribution_scalar_valid(up, scale) for _ in range(2)]
            with self.Cache(model) as cache:
                with torch.enable_grad():
                    self.assertEqual(model(), [True, True])
                with torch.no_grad():
                    model.train()
                    self.assertEqual(model(), [True, True])
                    model.eval()
                    model.refiner.heads[-1].train()
                    self.assertEqual(model(), [True, True])
                    model.eval()
                with torch.inference_mode():
                    up = torch.tensor([0.5])
                    self.assertEqual(model(), [True, True])
                    up.fill_(float('nan'))
                    self.assertEqual(model(), [False, False])
            self.assertEqual(cache.report(), dict(forwards=5,
                scalar_valid=dict(calls=10, builds=10, cache_hits=0, bypasses=10)))

    def test_multiple_contexts_rejected_and_outside_forward_is_uncached(self):
        with setup_model() as (module, model, _), torch.no_grad():
            with self.Cache(model) as cache:
                original = module._distribution_scalar_valid
                with self.assertRaisesRegex(RuntimeError, 'Only one'):
                    with self.Cache(model):
                        pass
                self.assertIs(module._distribution_scalar_valid, original)
                self.assertTrue(module._distribution_scalar_valid(model.up, model.reg_scale))
                model.reg_scale.zero_()
                self.assertFalse(module._distribution_scalar_valid(model.up, model.reg_scale))
            self.assertEqual(cache.report(), dict(forwards=0,
                scalar_valid=dict(calls=0, builds=0, cache_hits=0, bypasses=0)))


if __name__ == '__main__':
    unittest.main()
