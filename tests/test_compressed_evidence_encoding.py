"""Narrow internal evidence encoding against a zero-padded wide reference."""
import unittest

import torch
from torch import nn

from src.zoo.dfine.pred_strip_head import encode_distribution_candidates
from tools.g5_wide_band import encode_wide_band
from tests.test_g5_wide_band import candidate_grid


class CompressedEvidenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(92)
        self.projected = torch.randn(2, 4, 20, 20)
        self.grid = candidate_grid([.2, 1., .08])
        self.mask = torch.ones(self.grid.shape[:-1], dtype=torch.bool)
        self.mask[0, 1, :5] = False
        self.grid = self.grid.masked_fill(~self.mask[..., None], 0)
        self.rows = torch.tensor([1, 0, 1])
        self.small = nn.Sequential(nn.Conv2d(4, 4, 3, padding=1, groups=4), nn.ReLU(),
                                   nn.Conv2d(4, 4, 1), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(7 * 4, 8), nn.ReLU())
        self.padded = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1, groups=8), nn.ReLU(),
                                    nn.Conv2d(8, 8, 1), nn.ReLU())
        self.padded_fusion = nn.Sequential(nn.Linear(7 * 8, 8), nn.ReLU())
        with torch.no_grad():
            for value in self.padded.parameters():
                value.zero_()
            self.padded[0].weight[:4].copy_(self.small[0].weight)
            self.padded[0].bias[:4].copy_(self.small[0].bias)
            self.padded[2].weight[:4, :4].copy_(self.small[2].weight)
            self.padded[2].bias[:4].copy_(self.small[2].bias)
            self.padded_fusion[0].weight.zero_()
            self.padded_fusion[0].weight.view(8, 7, 8)[:, :, :4].copy_(self.fusion[0].weight.view(8, 7, 4))
            self.padded_fusion[0].bias.copy_(self.fusion[0].bias)

    def arguments(self, padded=False):
        projected = torch.cat((self.projected, torch.zeros_like(self.projected)), 1) if padded else self.projected
        return (projected, self.grid, self.mask, self.rows,
                self.padded if padded else self.small,
                self.padded_fusion if padded else self.fusion, 8, 5, 2)

    def test_native_fallback_narrow_internal_width_keeps_output_width(self):
        expected = encode_distribution_candidates(*self.arguments(True))
        actual = encode_distribution_candidates(*self.arguments())
        self.assertEqual(actual.shape, (3, 4, 33, 8))
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)

    def test_wide_and_oversized_fallback_keep_readout_order(self):
        kwargs = dict(step_px=1., image_size=(320, 320),
                      fallback_encode=encode_distribution_candidates, wide_chunk_size=2)
        expected = encode_wide_band(*self.arguments(True), **kwargs)
        actual = encode_wide_band(*self.arguments(), **kwargs)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
        self.assertEqual(actual.shape[-1], 8)

    def test_gradient_reaches_narrow_projection_encoder_and_full_readout(self):
        self.projected.requires_grad_(True)
        value = encode_wide_band(*self.arguments(), step_px=1., image_size=(320, 320),
                                 fallback_encode=encode_distribution_candidates)
        value.square().mean().backward()
        for tensor in [self.projected, self.small[0].weight, self.small[2].weight,
                       self.fusion[0].weight]:
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
