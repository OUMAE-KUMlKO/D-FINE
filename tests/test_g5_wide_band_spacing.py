import math
import unittest

import torch
from torch import nn

from tests.test_g5_cache_diagnostic import setup_model
from tests.test_g5_wide_band import candidate_grid, linear_features
from src.zoo.dfine.pred_strip_head import encode_distribution_candidates
from tools import g5_wide_band
from tools.g5_cache_diagnostic import G5CacheDiagnostic
from tools.g5_wide_band_spacing import WideBandSpacingEvidence


def configure_g5_strips(model):
    for head in model.refiner.heads:
        head.normal_points = 7
        head.offset_pixels = 8.0
        head.strip_encoder[0] = nn.Conv2d(64, 64, 3, padding=1, groups=64)
        head.edge_fusion[0] = nn.Linear(7 * 64, 64)


class WideBandSpacingTests(unittest.TestCase):
    def test_dw_reads_at_original_physical_spacing_on_each_axis(self):
        with setup_model() as (model, _), torch.inference_mode():
            configure_g5_strips(model)
            head = model.refiner.heads[0]
            depthwise = head.strip_encoder[0]
            depthwise.weight.zero_()
            depthwise.weight[:, 0, 1, 2] = 1
            depthwise.bias.zero_()

            image_size = (640, 560)
            grid = candidate_grid([0.375, 1.0, 0.002])
            valid = torch.ones_like(grid[..., 0], dtype=torch.bool)
            valid[2, 0] = False
            projected = linear_features()[:1].expand(-1, 64, -1, -1).contiguous()
            args = (projected, grid, valid, torch.zeros(3, dtype=torch.long),
                    head.strip_encoder, head.edge_fusion, 64, 5, 2)
            options = dict(step_px=2, image_size=image_size, wide_chunk_size=128,
                           fallback_encode=encode_distribution_candidates)
            expected = g5_wide_band.encode_wide_band(*args, **options)
            calls = []
            hook = depthwise.register_forward_hook(
                lambda _module, inputs, output: calls.append((inputs[0], output))
            )
            try:
                with WideBandSpacingEvidence(model, image_size=image_size):
                    actual = g5_wide_band.encode_wide_band(*args, **options)
                    self.assertNotIn("forward", vars(depthwise))
            finally:
                hook.remove()

            samples, shifted = next((x, y) for x, y in calls if x.shape[-1] == 64)
            span_px = [0.375 * pixels / 2 for pixels in (560, 640, 560, 640)]
            step = torch.tensor([span / math.ceil(span / 2) for span in span_px])
            center = samples[:, 0, 2, 4]
            slope = (samples[:, 0, 2, 5] - center) / step
            torch.testing.assert_close(shifted[:, 0, 2, 4], center + slope * (8 / 3))
            self.assertFalse(torch.equal(actual[0], expected[0]))
            # The oversized query falls back and the subpixel span is unsupported.
            torch.testing.assert_close(actual[1:], expected[1:], rtol=0, atol=0)

    def test_context_preserves_shared_cache_counters_and_restores_on_error(self):
        with setup_model() as (model, inputs), torch.inference_mode():
            configure_g5_strips(model)
            original_chunk = g5_wide_band._encode_chunk
            depthwise = model.refiner.heads[0].strip_encoder[0]

            def fail_depthwise(_module, _inputs, _output):
                raise RuntimeError("deliberate depthwise failure")

            with self.assertRaisesRegex(RuntimeError, "deliberate depthwise failure"):
                with WideBandSpacingEvidence(model, image_size=(64, 64)) as spacing, \
                        G5CacheDiagnostic(model, "shared_evidence") as cache:
                    model(*inputs)
                    wide_report = spacing.report()
                    layers = cache.report()["layers"]
                    self.assertEqual(wide_report["wide_chunk_size"], 128)
                    self.assertEqual(wide_report["encoded_queries"], 3)
                    self.assertEqual(layers[0]["encode_calls"], 1)
                    for counter in ("grid_sample_calls", "strip_encoder_calls", "edge_fusion_calls"):
                        self.assertEqual([layer[counter] for layer in layers], [1, 0, 0, 0, 0, 0])
                    self.assertEqual([layer["evidence_cache_hits"] for layer in layers], [0, 1, 1, 1, 1, 1])
                    hook = depthwise.register_forward_hook(fail_depthwise)
                    try:
                        model(*inputs)
                    finally:
                        hook.remove()

            self.assertIs(g5_wide_band._encode_chunk, original_chunk)
            self.assertNotIn("forward", vars(depthwise))
            self.assertNotIn("forward", vars(model))


if __name__ == "__main__":
    unittest.main()
