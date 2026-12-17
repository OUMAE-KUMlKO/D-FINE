"""Exact CPU readout semantics and strict dynamic graph capture."""

import unittest
from unittest.mock import patch

import torch
from torch import nn

from tools import g5_wide_band as wide
from tools.g5_band_readout_fusion import G5BandReadoutFusion


def reference_readout(pooled, target_fraction, target_valid, interval_count):
    """The original wide-chunk statements, before helper extraction."""
    row_count, edge_count, _, normal_points = target_fraction.shape
    patch_count = row_count * edge_count
    last_column = interval_count.reshape(patch_count, 1)
    readout = target_fraction.reshape(patch_count, -1).clamp(0, 1) * last_column
    left = readout.long()
    right = (left + 1).minimum(last_column)
    left_features = pooled.gather(2, left[:, None, :].expand(-1, pooled.shape[1], -1))
    right_features = pooled.gather(2, right[:, None, :].expand(-1, pooled.shape[1], -1))
    features = torch.lerp(left_features, right_features, (readout - left)[:, None, :])
    features = features.masked_fill(~target_valid.reshape(patch_count, 1, -1), 0)
    return features.transpose(1, 2).reshape(-1, normal_points * pooled.shape[1])


class ReadoutModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.refiner = nn.Module()
        self.refiner.heads = nn.ModuleList([nn.Identity() for _ in range(6)])

    def forward(self, *args):
        return wide._readout_features(*args)


class BandReadoutFusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(141)
        self.model = ReadoutModel().eval()

    def fixture(self, width=32, rows=2):
        channels, edges, candidates, normal_points = 64, 4, 5, 7
        pooled = torch.randn(rows * edges, channels, width)
        fractions = torch.tensor([-.3, 0., .125, .5, .999, 1., 1.3])
        fractions = fractions.expand(rows, edges, candidates, normal_points).clone()
        valid = torch.rand_like(fractions) > .2
        intervals = torch.randint(width, (rows, edges))
        intervals[:, 0] = 0
        intervals[:, 1] = width - 1
        return pooled, fractions, valid, intervals

    def equal(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    def test_eager_fractional_readout_endpoints_and_multiple_widths(self):
        original = wide._readout_features
        with G5BandReadoutFusion(self.model, compile_readout=False) as fusion, torch.no_grad():
            for width in (1, 8, 32, 64, 128):
                with self.subTest(width=width):
                    args = self.fixture(width)
                    self.equal(self.model(*args), reference_readout(*args))
            self.assertEqual(fusion.report()['eager_calls'], 5)
            self.assertEqual(fusion.report()['compiled_calls'], 0)
            self.assertEqual(fusion.report()['bypasses'], 0)
        self.assertIs(wide._readout_features, original)
        self.assertNotIn('forward', vars(self.model))

    def test_invalid_nan_evidence_is_zeroed_after_lerp(self):
        args = list(self.fixture())
        args[0][0].fill_(float('nan'))
        args[2][:, 0].fill_(False)
        # Also exercise masked last-column values, with a finite valid neighbour.
        args[0][1, :, -1] = float('inf')
        args[2][0, 1, :, 4:] = False
        with G5BandReadoutFusion(self.model, compile_readout=False), torch.no_grad():
            actual = self.model(*args)
            self.equal(actual, reference_readout(*args))
        self.assertTrue(torch.equal(actual[:5], torch.zeros_like(actual[:5])))

    def test_actual_dynamic_fullgraph_capture_with_eager_backend(self):
        with G5BandReadoutFusion(self.model, backend='eager') as fusion, torch.no_grad():
            for width, rows in ((8, 1), (32, 3), (128, 2), (1, 1)):
                args = self.fixture(width, rows)
                self.equal(self.model(*args), reference_readout(*args))
            self.assertEqual(fusion.report()['compiled_calls'], 4)
            self.assertEqual(fusion.report()['bypasses'], 0)

    def test_ineligible_forward_and_unrelated_direct_call_keep_original(self):
        for mode in ('training', 'grad', 'double'):
            with self.subTest(mode=mode):
                self.model.train(mode == 'training')
                args = list(self.fixture())
                if mode == 'double':
                    args[0], args[1] = args[0].double(), args[1].double()
                with G5BandReadoutFusion(self.model, compile_readout=False) as fusion:
                    with torch.set_grad_enabled(mode == 'grad'):
                        self.equal(self.model(*args), reference_readout(*args))
                    self.assertEqual(fusion.report()['bypasses'], 1)
                    with torch.no_grad():
                        self.equal(wide._readout_features(*args), reference_readout(*args))
                    self.assertEqual(fusion.report()['bypasses'], 1)

    def test_compile_options_and_exception_restore(self):
        original = wide._readout_features
        args = self.fixture()
        with patch('torch.compile', side_effect=lambda function, **kwargs: function) as compile_call:
            with G5BandReadoutFusion(self.model), torch.no_grad():
                self.equal(self.model(*args), reference_readout(*args))
            self.assertEqual(compile_call.call_args.kwargs,
                             dict(backend='inductor', fullgraph=True, dynamic=True))
        with patch('torch.compile', return_value=lambda *args: (_ for _ in ()).throw(
                RuntimeError('compile failure'))):
            with self.assertRaisesRegex(RuntimeError, 'compile failure'):
                with G5BandReadoutFusion(self.model), torch.no_grad():
                    self.model(*args)
        self.assertIs(wide._readout_features, original)
        self.assertNotIn('forward', vars(self.model))
        with G5BandReadoutFusion(self.model, compile_readout=False), torch.no_grad():
            self.equal(self.model(*args), reference_readout(*args))

    def test_forward_exception_clears_active_scope_before_next_call(self):
        args = self.fixture()
        with G5BandReadoutFusion(self.model, compile_readout=False) as fusion, torch.no_grad():
            bad = (*args[:3], torch.full_like(args[3], args[0].shape[-1] + 2))
            with self.assertRaises(RuntimeError):
                self.model(*bad)
            self.assertFalse(fusion._forward_active)
            self.equal(self.model(*args), reference_readout(*args))
            self.assertEqual(fusion.report()['eager_calls'], 1)


if __name__ == '__main__':
    unittest.main()
