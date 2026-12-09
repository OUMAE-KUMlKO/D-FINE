import importlib
from pathlib import Path
import unittest

import torch
from torch import nn

from tests.test_g5_cache_diagnostic import setup_model
from tools.g5_cache_diagnostic import G5CacheDiagnostic
from src.zoo.dfine.pred_strip_head import encode_distribution_candidates


def wide_band_module():
    path = Path(__file__).resolve().parents[1] / "tools/g5_wide_band.py"
    assert path.is_file(), "G5 wide-band prototype is missing"
    return importlib.import_module("tools.g5_wide_band")


def candidate_grid(spans):
    candidates = torch.linspace(-0.5, 0.5, 33)
    offsets = torch.linspace(-0.5, 0.5, 7)
    tangent = torch.linspace(-0.5, 0.5, 5).view(1, 1, 5, 1)
    normal = torch.tensor(spans).view(-1, 1, 1, 1) * (
        0.75 * candidates.view(1, 33, 1, 1) + 0.25 * offsets.view(1, 1, 1, 7)
    )
    normal, tangent = torch.broadcast_tensors(normal, tangent)
    return torch.stack((
        torch.stack((-normal, tangent), dim=-1),
        torch.stack((tangent, -normal), dim=-1),
        torch.stack((normal, tangent), dim=-1),
        torch.stack((tangent, normal), dim=-1),
    ), dim=1)


def linear_features():
    coordinates = (torch.arange(20) + 0.5) / 10 - 1
    feature = coordinates[None, :] + 2 * coordinates[:, None]
    return torch.stack((feature, feature + 4))[:, None]


def normal_fusion():
    fusion = nn.Linear(7, 1, bias=False)
    with torch.no_grad():
        fusion.weight.copy_(torch.arange(1.0, 8.0).view(1, 7))
    return fusion


def baseline_args(grid, mask, rows=None, encoder=None, fusion=None, projected=None):
    return (
        linear_features() if projected is None else projected, grid, mask,
        torch.zeros(len(grid), dtype=torch.long) if rows is None else rows,
        nn.Identity() if encoder is None else encoder,
        normal_fusion() if fusion is None else fusion, 1, 5, 1,
    )


class WideBandTests(unittest.TestCase):
    def encode(self, args, *, step_px=1, image_size=(64, 64), buckets=(32, 64, 128),
               fallback=encode_distribution_candidates):
        return wide_band_module().encode_wide_band(
            *args, step_px=step_px, image_size=image_size, buckets=buckets,
            fallback_encode=fallback,
        )

    def test_directions_and_linear_candidate_readout(self):
        grid = candidate_grid([0.5])
        mask = torch.ones(grid.shape[:-1], dtype=torch.bool)
        encoder = nn.Identity()
        args = baseline_args(grid, mask, encoder=encoder)
        expected = encode_distribution_candidates(*args)
        sampled = []
        hook = encoder.register_forward_pre_hook(lambda _module, args: sampled.append(args[0]))
        try:
            for step_px in (1, 2, 8 / 3):
                torch.testing.assert_close(self.encode(args, step_px=step_px), expected)
        finally:
            hook.remove()
        self.assertEqual(len(sampled), 3)
        for band in sampled:
            normal_slopes = band[:, 0, 2, 1] - band[:, 0, 2, 0]
            self.assertEqual(normal_slopes.sign().tolist(), [-1, -1, 1, 1])
            self.assertTrue((band[:, 0, 4, 0] > band[:, 0, 0, 0]).all())

    def test_invalid_placeholders_do_not_contribute(self):
        grid = candidate_grid([1.0])
        mask = torch.ones(grid.shape[:-1], dtype=torch.bool)
        mask[:, :, :, 1, :] = False
        mask[:, :, :11] = False
        mask[:, 2] = False
        original = grid.masked_fill(~mask[..., None], 0)
        invalid_nan = grid.masked_fill(~mask[..., None], float("nan"))
        expected = encode_distribution_candidates(*baseline_args(original, mask))
        torch.testing.assert_close(self.encode(baseline_args(original, mask)), expected)
        torch.testing.assert_close(self.encode(baseline_args(invalid_nan, mask)), expected)

    def test_batches_buckets_and_fallback_keep_query_order(self):
        grid = candidate_grid([0.7, 0.2, 0.5, 1.0, 0.08])
        mask = torch.ones(grid.shape[:-1], dtype=torch.bool)
        rows = torch.tensor([1, 0, 0, 0, 1])
        args = baseline_args(grid, mask, rows=rows)
        fallback_rows = []

        def fallback(*args):
            fallback_rows.append(args[1])
            return encode_distribution_candidates(*args)

        expected = encode_distribution_candidates(*args)
        actual = self.encode(args, image_size=(320, 320), fallback=fallback)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(len(fallback_rows), 1)
        torch.testing.assert_close(fallback_rows[0], grid[[3]])

    def test_backward_reaches_projection_encoder_and_fusion(self):
        grid = candidate_grid([0.5, 1.0])
        mask = torch.ones(grid.shape[:-1], dtype=torch.bool)
        projected = linear_features().requires_grad_()
        encoder = nn.Conv2d(1, 1, (3, 3), padding=1)
        fusion = normal_fusion()
        args = baseline_args(grid, mask, encoder=encoder, fusion=fusion, projected=projected)
        self.encode(args, image_size=(320, 320)).square().mean().backward()
        for value in (projected, encoder.weight, fusion.weight):
            self.assertIsNotNone(value.grad)
            self.assertTrue(value.grad.isfinite().all())
            self.assertGreater(value.grad.abs().sum().item(), 0)

    def test_wide_chunk_size_changes_batching_and_preserves_fallback(self):
        grid = candidate_grid([0.08] * 40 + [1.0])
        mask = torch.ones(grid.shape[:-1], dtype=torch.bool)
        encoder = nn.Conv2d(1, 1, (3, 3), padding=1)
        args = (*baseline_args(grid, mask, encoder=encoder)[:-1], 32)
        wide_batches = []
        fallback_chunk_sizes = []

        def count_wide_batch(_module, args):
            if args[0].shape[-1] == 32:
                wide_batches.append(args[0].shape[0] // 4)

        def fallback(*args):
            fallback_chunk_sizes.append(args[-1])
            return encode_distribution_candidates(*args)

        encode = wide_band_module().encode_wide_band
        hook = encoder.register_forward_pre_hook(count_wide_batch)
        try:
            expected = encode(*args, step_px=1, image_size=(320, 320), fallback_encode=fallback)
            actual = encode(*args, step_px=1, image_size=(320, 320), fallback_encode=fallback,
                            wide_chunk_size=128)
        finally:
            hook.remove()
        torch.testing.assert_close(actual, expected)
        self.assertEqual(wide_batches, [32, 8, 40])
        self.assertEqual(fallback_chunk_sizes, [32, 32])

    def test_context_shares_once_and_restores_after_error(self):
        wide_band = wide_band_module().WideBandEvidence
        with setup_model() as (model, args), torch.inference_mode():
            head_module = importlib.import_module(type(model.refiner.heads[0]).__module__)
            original_encode = head_module.encode_distribution_candidates
            original_forward = model.forward
            expected = model(*args)
            with self.assertRaisesRegex(RuntimeError, "deliberate forward failure"):
                with wide_band(model, 2, image_size=(64, 64), wide_chunk_size=128) as wide:
                    with G5CacheDiagnostic(model, "shared_evidence") as cache:
                        model(*args)
                        report = cache.report()
                        self.assertEqual(report["layers"][0]["encode_calls"], 1)
                        self.assertEqual(sum(layer["evidence_cache_hits"]
                                             for layer in report["layers"]), 5)
                        wide_report = wide.report()
                        self.assertEqual(wide_report["encoded_queries"], 3)
                        self.assertEqual(wide_report["wide_chunk_size"], 128)
                        self.assertEqual(wide_report["fallback_chunk_size"], 2)
                        model.fail_after_first = True
                        model(*args)
            self.assertIs(head_module.encode_distribution_candidates, original_encode)
            self.assertEqual(model.forward, original_forward)
            model.fail_after_first = False
            torch.testing.assert_close(model(*args), expected)

    def test_checkpointed_wide_band_trains_first_encoder_under_autocast(self):
        with setup_model() as (model, inputs):
            model.train()
            model.checkpoint_strips = False
            feature, query, boxes = inputs
            inputs = feature.bfloat16(), query.bfloat16(), boxes
            first = model.refiner.heads[0]
            encoded_dtypes = []
            hook = first.strip_encoder.register_forward_pre_hook(
                lambda _module, args: encoded_dtypes.append(args[0].dtype)
            )
            try:
                with wide_band_module().WideBandEvidence(
                    model, 2, image_size=(64, 64), wide_chunk_size=128,
                ) as wide, G5CacheDiagnostic(
                    model, "shared_evidence", checkpoint_encoding=True,
                ) as cache:
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        outputs = model(*inputs)
                    forward_calls = len(encoded_dtypes)
                    layers = cache.report()["layers"]
                    self.assertEqual(layers[0]["encode_calls"], 1)
                    self.assertEqual([layer["evidence_cache_hits"] for layer in layers], [0, 1, 1, 1, 1, 1])
                    self.assertEqual(wide.report()["encoded_queries"], 3)
                    outputs[-1]["calibrated_corners"].square().mean().backward()
            finally:
                hook.remove()

            self.assertGreater(len(encoded_dtypes), forward_calls)
            self.assertEqual(set(encoded_dtypes), {torch.float32})
            for name in ("projection", "strip_encoder", "edge_fusion"):
                gradients = [parameter.grad for parameter in getattr(first, name).parameters()]
                self.assertTrue(all(grad is not None and grad.isfinite().all() for grad in gradients), name)
                self.assertGreater(sum(grad.abs().sum().item() for grad in gradients), 0, name)


if __name__ == "__main__":
    unittest.main()
