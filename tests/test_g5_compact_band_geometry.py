"""Exact compact geometry checks using the real G5 candidate-grid producer."""

from contextlib import ExitStack
import importlib
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_all_layer_strip import make_model
from src.zoo.dfine.pred_strip_head import PredictionStripHead
from src.zoo.dfine.strip_probability_head import StripProbabilityHead
from tools import g5_wide_band as wide
from tools.g5_cache_diagnostic import G5CacheDiagnostic
from tools.g5_decode_reuse import G5DecodeReuse
from tools.g5_fixed_geometry_cache import G5FixedGeometryCache
from tools.g5_scalar_validation_cache import G5ScalarValidationCache
from tools.shared_g5_inference_fastpath import SharedG5InferenceFastpath


class CompactBandGeometryTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.g5_compact_band_geometry'),
                             'Compact band geometry is not implemented')
        self.module = importlib.import_module('tools.g5_compact_band_geometry')
        self.Context = self.module.G5CompactBandGeometry
        self.original = wide._band_geometry
        self.vertical = torch.tensor([True, False, True, False])
        self.outward = torch.tensor([-1, -1, 1, 1])
        torch.manual_seed(61)

    def equal(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    def real_grid(self, *, offset=4., size=(640, 640), single_column=False, empty=False):
        head = StripProbabilityHead(4, 4, hidden_dim=4, num_points=5,
                                    normal_points=7, offset_pixels=offset)
        boxes = torch.tensor([
            [0.5, 0.5, 0.3, 0.4], [0.5, 0.5, 1., 1.],
            [-0.1, 0.5, 0.4, 0.5], [0.5, 1.1, 0.3, 0.4],
            [0.5, 0.5, 0., 0.2], [0.5, 0.5, 0.3, -0.2],
            [float('nan'), 0.5, 0.3, 0.2], [0.5, 0.5, float('inf'), 0.2],
            [0.5, 0.5, 1e30, 1e30], [0.5, 0.5, 0.2, 0.2],
        ])
        positions = torch.linspace(-0.1, 1.1, 33).expand(len(boxes), 4, -1).clone()
        positions[0, 0, 0], positions[0, 2, -1] = 0., 1.
        positions[1, 0, 0] = float('nan')
        positions[1, 1, 1] = float('inf')
        distribution_valid = torch.ones(len(boxes), dtype=torch.bool)
        distribution_valid[-1] = False
        if single_column:
            positions.fill_(0.5)
        if empty:
            boxes, positions, distribution_valid = boxes[:0], positions[:0], distribution_valid[:0]
        grid, point_valid, _ = PredictionStripHead._candidate_grid(
            head, positions, boxes, distribution_valid, size)
        return grid, point_valid

    def test_real_candidate_grid_full_tuples_exact(self):
        with torch.no_grad():
            for size in ((640, 640), (480, 800)):
                for offset, single_column in ((4., False), (4000., True)):
                    with self.subTest(size=size, offset=offset):
                        grid, valid = self.real_grid(offset=offset, size=size,
                                                    single_column=single_column)
                        args = (grid, valid, size, 2., self.vertical, self.outward)
                        expected = self.original(*args)
                        self.equal(self.module._compact_band_geometry(*args), expected)
                        # The test contract comes from the real producer, not
                        # arbitrary grid values with invented masking semantics.
                        self.assertTrue(torch.equal(grid[~valid], -torch.ones_like(grid[~valid])))
                        if single_column:
                            self.assertEqual(expected[1][0].count_nonzero(), 0)
                            self.assertTrue(torch.equal(expected[2][0], torch.ones(4, dtype=torch.long)))
                        else:
                            self.assertTrue(bool((expected[2][0] > 128).any()))
                        self.assertEqual(expected[4][4:8].count_nonzero(), 0)
                        self.assertEqual(expected[3][4:8].count_nonzero(), 0)

    def test_empty_real_grid_is_exact(self):
        grid, valid = self.real_grid(empty=True)
        args = (grid, valid, (640, 640), 2., self.vertical, self.outward)
        self.equal(self.module._compact_band_geometry(*args), self.original(*args))

    def stack(self, model):
        stack = ExitStack()
        for context in (
            wide.WideBandEvidence(model, 2., image_size=(16, 24), collect_stats=False),
            G5CacheDiagnostic(model, 'shared_evidence'),
            SharedG5InferenceFastpath(model), G5ScalarValidationCache(model),
            G5DecodeReuse(model),
            G5FixedGeometryCache(model, allow_fixed_inference_reference=True),
        ):
            stack.enter_context(context)
        return stack

    def model(self):
        model = make_model(checkpoint_strips=False, use_log_prior=False,
                           normal_points=7, query_fusion='channel_gate').eval()
        with torch.no_grad():
            for head in model.refiner.heads:
                head.score_head[-1].weight.normal_(std=0.05)
        return model

    def test_full_six_layer_context_stack_exact_and_restored(self):
        model = self.model()
        images = torch.randn(1, 3, 16, 24)
        state = {key: value.clone() for key, value in model.state_dict().items()}
        with self.stack(model), torch.inference_mode():
            expected = model(images)
            with self.Context(model) as context:
                self.equal(model(images), expected)
                self.equal(model(images), expected)
                self.assertIsNot(wide._band_geometry, self.original)
            self.assertIs(wide._band_geometry, self.original)
        self.assertEqual(context.report(), dict(calls=2, compact_calls=2, bypasses=0))
        self.equal(model.state_dict(), state)

    def test_train_and_grad_enabled_bypass(self):
        for mode in ('grad', 'training', 'head_training'):
            with self.subTest(mode=mode):
                model = self.model()
                images = torch.randn(1, 3, 16, 24)
                if mode == 'training':
                    model.train()
                    model.decoder.num_denoising = 0
                if mode == 'head_training':
                    model.refiner.heads[0].train()
                # The support/zero fastpath intentionally forbids training
                # and gradients; only wide/shared are prerequisites here.
                with wide.WideBandEvidence(model, 2., image_size=(16, 24)), \
                        G5CacheDiagnostic(model, 'shared_evidence'), \
                        torch.set_grad_enabled(mode == 'grad'):
                    expected = model(images)
                    with self.Context(model) as context:
                        self.equal(model(images), expected)
                self.assertEqual(context.report(), dict(calls=1, compact_calls=0, bypasses=1))
                self.assertIs(wide._band_geometry, self.original)

    def test_unknown_direct_calls_bypass_and_exception_restores(self):
        model = self.model()
        grid, valid = self.real_grid()
        args = (grid, valid, (640, 640), 2., self.vertical, self.outward)
        with self.stack(model), torch.no_grad():
            with self.assertRaisesRegex(RuntimeError, 'deliberate failure'):
                with self.Context(model) as context:
                    self.equal(wide._band_geometry(*args), self.original(*args))
                    with self.assertRaisesRegex(RuntimeError, 'Only one'):
                        with self.Context(model):
                            pass
                    raise RuntimeError('deliberate failure')
            self.assertIs(wide._band_geometry, self.original)
        self.assertEqual(context.report(), dict(calls=1, compact_calls=0, bypasses=1))
        self.assertIsNone(self.Context._owner)

    def test_requires_target_wide_shared_context(self):
        model = self.model()
        for mode in (None, 'baseline'):
            with self.subTest(mode=mode), ExitStack() as stack:
                if mode:
                    stack.enter_context(wide.WideBandEvidence(model, 2.))
                    stack.enter_context(G5CacheDiagnostic(model, mode))
                with self.assertRaisesRegex(RuntimeError, 'wide.*shared'):
                    with self.Context(model):
                        pass
                self.assertIs(wide._band_geometry, self.original)
                self.assertIsNone(self.Context._owner)


if __name__ == '__main__':
    unittest.main()
