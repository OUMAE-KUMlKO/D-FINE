"""CPU checks for moving only the wide encoder's tangent pooling before PW."""

from contextlib import contextmanager
import importlib
from pathlib import Path
import unittest

import torch
from torch import nn

from tests.test_g5_cache_diagnostic import setup_model
from tests.test_g5_wide_band import candidate_grid
from src.zoo.dfine.pred_strip_head import encode_distribution_candidates
from tools import g5_wide_band as wide
from tools.g5_cache_diagnostic import G5CacheDiagnostic


@contextmanager
def configured_model():
    with setup_model() as (model, inputs):
        for head in model.refiner.heads:
            head.num_points = 5
            head.normal_points = 7
            head.strip_encoder[0] = nn.Conv2d(64, 64, 3, padding=1, groups=64)
            head.edge_fusion[0] = nn.Linear(7 * 64, 64)
        yield model.eval().requires_grad_(False), inputs


class EarlyTangentPoolTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / 'tools/g5_early_tangent_pool.py'
        self.assertTrue(path.is_file(), 'Early tangent pooling context is missing')
        self.Context = importlib.import_module('tools.g5_early_tangent_pool').G5EarlyTangentPool

    def encode(self, model, grid, valid, *, buckets=(32, 64, 128)):
        head = model.refiner.heads[0]
        return wide.encode_wide_band(
            torch.randn(1, 64, 12, 13), grid, valid,
            torch.zeros(len(grid), dtype=torch.long), head.strip_encoder, head.edge_fusion,
            64, 5, 2, step_px=2, image_size=(64, 64), buckets=buckets,
            fallback_encode=encode_distribution_candidates, wide_chunk_size=128,
        )

    def test_actual_wide_path_keeps_dw_spatial_and_uses_one_pw_row(self):
        with configured_model() as (model, _), torch.inference_mode():
            encoder = model.refiner.heads[0].strip_encoder
            grid = candidate_grid([0.5])
            valid = torch.ones_like(grid[..., 0], dtype=torch.bool)
            valid[:, :, :, 1, :] = False
            valid[:, 2] = False
            grid = grid.masked_fill(~valid[..., None], 0)
            observed = {}
            handles = [
                encoder[0].register_forward_hook(lambda _m, x, y: observed.update(dw_in=x[0], dw_out=y)),
                encoder[2].register_forward_pre_hook(lambda _m, x: observed.update(pw_in=x[0])),
                encoder.register_forward_hook(lambda _m, _x, y: observed.update(encoded=y)),
            ]
            encoder[2].bias.fill_(1)
            original_parameters = tuple(id(p) for p in model.parameters())
            try:
                with self.Context(model) as context:
                    result = self.encode(model, grid, valid)
                    self.assertEqual(context.report()['wide_calls'], 1)
                    self.assertEqual(context.report()['fallback_calls'], 0)
                    self.assertEqual(original_parameters, tuple(id(p) for p in model.parameters()))
            finally:
                for handle in handles:
                    handle.remove()
            self.assertEqual(tuple(result.shape), (1, 4, 33, 64))
            self.assertTrue(torch.isfinite(result).all())
            self.assertEqual(observed['dw_in'].shape[-2], 5)
            self.assertEqual(observed['pw_in'].shape[-2], 1)
            mask = valid.any(dim=4).any(dim=2).reshape(4, 1, 5, 1)
            expected = observed['dw_out'].relu().masked_fill(~mask, 0).sum(2, keepdim=True)
            expected /= mask.sum(2, keepdim=True).clamp_min(1)
            torch.testing.assert_close(observed['pw_in'], expected)
            torch.testing.assert_close(observed['encoded'][2], torch.zeros_like(observed['encoded'][2]))

    def test_all_invalid_retains_zero_evidence_before_edge_fusion(self):
        with configured_model() as (model, _), torch.inference_mode():
            grid = candidate_grid([0.5])
            valid = torch.zeros_like(grid[..., 0], dtype=torch.bool)
            encoder = model.refiner.heads[0].strip_encoder
            encoder[2].bias.fill_(2)
            captured = []
            hook = encoder.register_forward_hook(lambda _m, _x, y: captured.append(y))
            try:
                with self.Context(model):
                    result = self.encode(model, grid.masked_fill(~valid[..., None], 0), valid)
            finally:
                hook.remove()
            self.assertEqual(captured[0].shape[-2], 1)
            self.assertEqual(torch.count_nonzero(captured[0]).item(), 0)
            expected = model.refiner.heads[0].edge_fusion(torch.zeros(132, 448)).reshape(1, 4, 33, 64)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_agrees_with_original_when_pw_outputs_stay_nonnegative(self):
        with configured_model() as (model, _), torch.inference_mode():
            pw = model.refiner.heads[0].strip_encoder[2]
            pw.weight.abs_()
            pw.bias.fill_(0.5)
            grid = candidate_grid([0.5, 0.25])
            valid = torch.ones_like(grid[..., 0], dtype=torch.bool)
            valid[:, :, :, 1, :] = False
            valid[0, 2] = False
            valid[1, :, :7] = False
            grid = grid.masked_fill(~valid[..., None], 0)
            torch.manual_seed(23)
            expected = self.encode(model, grid, valid)
            with self.Context(model):
                torch.manual_seed(23)
                actual = self.encode(model, grid, valid)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_forced_fallback_is_exact_and_restores_method_and_global(self):
        with configured_model() as (model, _), torch.inference_mode():
            encoder = model.refiner.heads[0].strip_encoder
            original_forward, original_chunk = encoder.forward, wide._encode_chunk
            grid = candidate_grid([0.5])
            valid = torch.ones_like(grid[..., 0], dtype=torch.bool)
            torch.manual_seed(19)
            expected = self.encode(model, grid, valid, buckets=(1,))
            with self.Context(model) as context:
                torch.manual_seed(19)
                actual = self.encode(model, grid, valid, buckets=(1,))
                self.assertEqual(context.report()['wide_calls'], 0)
                self.assertEqual(context.report()['fallback_calls'], 1)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(encoder.forward, original_forward)
            self.assertNotIn('forward', vars(encoder))
            self.assertIs(wide._encode_chunk, original_chunk)

    def test_shared_cache_wrapping_and_failure_restore(self):
        with configured_model() as (model, inputs), torch.inference_mode():
            encoder = model.refiner.heads[0].strip_encoder
            original_forward, original_chunk = encoder.forward, wide._encode_chunk
            with self.assertRaisesRegex(RuntimeError, 'deliberate PW failure'):
                with self.Context(model) as context, \
                        wide.WideBandEvidence(model, 2, image_size=(64, 64), wide_chunk_size=128), \
                        G5CacheDiagnostic(model, 'shared_evidence') as cache:
                    model(*inputs)
                    counters = cache.report()['layers']
                    self.assertEqual([row['strip_encoder_calls'] for row in counters], [1, 0, 0, 0, 0, 0])
                    self.assertEqual([row['evidence_cache_hits'] for row in counters], [0, 1, 1, 1, 1, 1])
                    self.assertEqual(context.report()['wide_calls'], 1)

                    def fail(_module, _inputs):
                        raise RuntimeError('deliberate PW failure')

                    hook = encoder[2].register_forward_pre_hook(fail)
                    try:
                        model(*inputs)
                    finally:
                        hook.remove()
            self.assertEqual(encoder.forward, original_forward)
            self.assertNotIn('forward', vars(encoder))
            self.assertIs(wide._encode_chunk, original_chunk)
            self.assertIsNone(self.Context._owner)
            self.assertIsNone(context._tangent_mask)

    def test_requires_eval_frozen_parameters_and_no_grad_execution(self):
        with configured_model() as (model, _):
            model.train()
            with self.assertRaisesRegex(ValueError, 'eval'):
                with self.Context(model):
                    pass
            model.eval().requires_grad_(True)
            with self.assertRaisesRegex(ValueError, 'frozen'):
                with self.Context(model):
                    pass
            model.requires_grad_(False)
            with self.Context(model):
                with self.assertRaisesRegex(RuntimeError, 'no_grad|inference_mode'):
                    model.refiner.heads[0].strip_encoder(torch.zeros(1, 64, 5, 7))
            model.refiner.heads[0].strip_encoder[2] = nn.Conv2d(64, 64, 3, padding=1).eval().requires_grad_(False)
            with self.assertRaisesRegex(ValueError, '64-channel G5 encoder'):
                with self.Context(model):
                    pass


if __name__ == '__main__':
    unittest.main()
