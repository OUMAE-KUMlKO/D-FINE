"""Exact CPU geometry and forward lifetime checks for fixed reference reuse."""

from contextlib import ExitStack
import importlib
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_all_layer_strip import make_model
from src.zoo.dfine import pred_strip_head as prediction
from src.zoo.dfine.all_layer_strip import LayerStripHeads
from tools.g5_cache_diagnostic import G5CacheDiagnostic
from tools.g5_decode_reuse import G5DecodeReuse
from tools.g5_scalar_validation_cache import G5ScalarValidationCache
from tools.g5_wide_band import WideBandEvidence
from tools.shared_g5_inference_fastpath import SharedG5InferenceFastpath


class GeometryModel(nn.Module):
    """Use real geometry inside the same parent LayerStripHeads call boundary."""
    def __init__(self):
        super().__init__()
        self.refiner = LayerStripHeads(6, in_channels=4, query_dim=4, hidden_dim=4)
        self.refs = torch.tensor([[[0.5, 0.5, 0.3, 0.2], [0.4, 0.6, 0.2, 0.3]]])
        self.up, self.scale = torch.tensor([0.5]), torch.tensor([4.0])
        self.change = None
        self.fail = False
        self.dn = 0
        self.unknown = False

        def geometry(index, feature, queries, boxes, image_size, distribution):
            refs = distribution['ref_points'].reshape(-1, 4)
            if self.unknown:
                refs = refs.clone()
            return prediction.PredictionStripHead._distribution_geometry(
                {**distribution, 'ref_points': refs,
                 'pred_corners': distribution['pred_corners'].reshape(-1, 20)},
                len(refs), refs.device)
        self.refiner.forward = geometry

    def forward(self):
        outputs = []
        for index in range(6):
            if self.change is not None:
                self.change(index)
            logits = torch.arange(40).reshape(1, 2, 20).float() * (index + 1)
            if index == 0:
                logits[0, 0, 0] = float('nan')
            outputs.append(self.refiner(index, None, None, self.refs, (64, 64), {
                'pred_corners': logits, 'ref_points': self.refs,
                'up': self.up, 'reg_scale': self.scale, 'num_denoising': self.dn,
            }))
            if self.fail:
                raise RuntimeError('deliberate failure')
        return outputs


class FixedGeometryCacheTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(hasattr(prediction, '_reference_valid'),
                        'Reference validity helper is not extracted')
        self.Cache = importlib.import_module('tools.g5_fixed_geometry_cache').G5FixedGeometryCache
        self.stamp = importlib.import_module('tools.g5_fixed_geometry_cache').restoration_stamp
        torch.manual_seed(19)

    def equal(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    def counts(self, cache, builds=1, hits=5, bypasses=0, forwards=1):
        row = dict(calls=6 * forwards, builds=builds, cache_hits=hits, bypasses=bypasses)
        self.assertEqual(cache.report(), dict(forwards=forwards,
            reference_valid=row, candidate_positions=row))

    def test_real_tuples_fresh_logits_recover_and_forward_caches_clear(self):
        model = GeometryModel().eval()
        stamp = self.stamp(model)
        with torch.no_grad():
            expected = model()
            with self.Cache(model) as cache:
                self.equal(model(), expected)
                self.equal(model(), expected)
                self.assertFalse(cache._reference_cache)
                self.assertFalse(cache._position_cache)
        self.assertEqual(expected[0][0][0].count_nonzero(), 0)
        self.assertGreater(expected[1][0][0].count_nonzero(), 0)
        self.assertFalse(torch.equal(expected[1][1], expected[2][1]))
        self.counts(cache, builds=2, hits=10, forwards=2)
        self.assertEqual(self.stamp(model), stamp)

    def test_source_replacement_layout_and_inplace_versions_miss(self):
        for changed in ('refs', 'up', 'scale', 'replacement', 'offset', 'stride'):
            with self.subTest(changed=changed), torch.no_grad():
                model = GeometryModel().eval()
                initial = model.refs.clone()
                def change(index):
                    if index != 1:
                        return
                    if changed in ('refs', 'up', 'scale'):
                        getattr(model, changed).add_(0.125)
                    elif changed == 'replacement':
                        model.refs = model.refs.clone()
                    elif changed == 'offset':
                        model.refs = torch.cat((initial, initial), dim=1)[:, 2:]
                    else:
                        model.refs = initial.transpose(1, 2).contiguous().transpose(1, 2)
                model.change = change
                expected = model()
                model.refs, model.up, model.scale = initial.clone(), torch.tensor([0.5]), torch.tensor([4.0])
                with self.Cache(model) as cache:
                    self.equal(model(), expected)
                self.assertEqual(cache.report()['candidate_positions']['builds'], 2)
                self.assertEqual(cache.report()['reference_valid']['builds'],
                                 1 if changed in ('up', 'scale') else 2)

    def test_invalid_refs_and_scalar_semantics_are_exact(self):
        for field, value in (('refs', float('nan')), ('refs', float('inf')),
                             ('refs', 0.), ('refs', -1.), ('up', float('nan')),
                             ('up', float('inf')), ('scale', 0.), ('scale', -4.)):
            with self.subTest(field=field, value=value), torch.no_grad():
                model = GeometryModel().eval()
                getattr(model, field).reshape(-1)[-1] = value
                expected = model()
                with self.Cache(model) as cache:
                    self.equal(model(), expected)
                self.counts(cache)

    def test_inference_defaults_bypass_and_explicit_source_contract_reuses(self):
        for trusted in (False, True):
            with self.subTest(trusted=trusted), torch.inference_mode():
                model = GeometryModel().eval()
                # Only refs are covered by the explicit immutability contract.
                with torch.inference_mode(False):
                    model.up, model.scale = torch.tensor([0.5]), torch.tensor([4.0])
                expected = model()
                with self.Cache(model, allow_fixed_inference_reference=trusted) as cache:
                    self.equal(model(), expected)
                self.counts(cache, builds=1 if trusted else 6,
                            hits=5 if trusted else 0, bypasses=0 if trusted else 6)

    def test_unknown_converted_refs_and_dn_grad_training_bypass(self):
        for mode in ('unknown', 'dn', 'grad', 'training', 'head_training'):
            with self.subTest(mode=mode), torch.set_grad_enabled(mode == 'grad'):
                model = GeometryModel().eval()
                model.unknown, model.dn = mode == 'unknown', int(mode == 'dn')
                if mode == 'training':
                    model.train()
                if mode == 'head_training':
                    model.refiner.heads[0].train()
                expected = model()
                with self.Cache(model, allow_fixed_inference_reference=True) as cache:
                    self.equal(model(), expected)
                self.counts(cache, builds=6, hits=0, bypasses=6)

    def test_inference_source_alias_replacement_and_unknown_flattening(self):
        with torch.inference_mode():
            model = GeometryModel().eval()
            with torch.inference_mode(False):
                model.up, model.scale = torch.tensor([0.5]), torch.tensor([4.0])
            def replace(index):
                if index == 1:
                    model.refs = model.refs.view_as(model.refs)
            model.change = replace
            with self.Cache(model, allow_fixed_inference_reference=True) as cache:
                expected = model()
            self.counts(cache, builds=2, hits=4)
            model.unknown = True
            with self.Cache(model, allow_fixed_inference_reference=True) as cache:
                self.equal(model(), expected)
            self.counts(cache, builds=6, hits=0, bypasses=6)

    def test_fp32_requirement_and_unversioned_scalars_bypass(self):
        model = GeometryModel().eval()
        model.refs = model.refs.double()
        with torch.no_grad(), self.Cache(model) as cache:
            model()
        self.counts(cache, builds=6, hits=0, bypasses=6)
        model.refs = model.refs.float()
        with torch.inference_mode():
            model.up = torch.tensor([0.5])
            with self.Cache(model) as cache:
                model()
        self.assertEqual(cache.report()['reference_valid']['cache_hits'], 5)
        self.assertEqual(cache.report()['candidate_positions']['bypasses'], 6)

    def test_exception_outside_parent_window_and_restore(self):
        model = GeometryModel().eval()
        stamp = self.stamp(model)
        with self.Cache(model) as cache, torch.no_grad():
            with self.assertRaisesRegex(RuntimeError, 'Only one'):
                with self.Cache(model):
                    pass
            model.fail = True
            with self.assertRaisesRegex(RuntimeError, 'deliberate failure'):
                model()
            self.assertIsNone(cache._active_sources)
            self.assertFalse(cache._reference_cache)
            self.assertFalse(cache._position_cache)
            model.fail = False
            model()
        self.assertEqual(self.stamp(model), stamp)
        self.assertEqual(cache.report()['reference_valid']['builds'], 2)
        with self.Cache(model) as outside, torch.no_grad():
            prediction._reference_valid(model.refs.reshape(-1, 4))
        self.assertEqual(outside.report()['reference_valid']['calls'], 0)

    def test_full_existing_stack_and_decode_reuse(self):
        model = make_model(checkpoint_strips=False, use_log_prior=False).eval()
        images = torch.randn(1, 3, 16, 24)
        stamp = self.stamp(model)
        with ExitStack() as stack:
            for context in (WideBandEvidence(model, 1, image_size=(16, 24)),
                            G5CacheDiagnostic(model, 'shared_evidence'),
                            SharedG5InferenceFastpath(model), G5ScalarValidationCache(model),
                            G5DecodeReuse(model)):
                stack.enter_context(context)
            with torch.inference_mode():
                expected = model(images)
            with self.Cache(model, allow_fixed_inference_reference=True) as cache, torch.inference_mode():
                self.equal(model(images), expected)
        self.counts(cache)
        self.assertEqual(self.stamp(model), stamp)

    def test_real_model_gradients_unchanged(self):
        model = make_model(checkpoint_strips=False, use_log_prior=False).eval()
        images = torch.randn(1, 3, 16, 24)
        with torch.no_grad():
            for head in model.refiner.heads:
                head.score_head[-1].weight.normal_(std=0.03)

        def run():
            model.zero_grad(set_to_none=True)
            result = model(images)
            (result['pred_boxes'].sum() + result['pred_logits'].sum()).backward()
            return result, {name: parameter.grad.clone() for name, parameter
                            in model.named_parameters() if parameter.grad is not None}

        expected = run()
        with self.Cache(model) as cache:
            self.equal(run(), expected)
        self.counts(cache, builds=6, hits=0, bypasses=6)


if __name__ == '__main__':
    unittest.main()
