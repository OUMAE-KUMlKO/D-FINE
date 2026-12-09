import unittest

import torch
from torch import nn

from tests.test_g5_cache_diagnostic import setup_model
from tests.test_g5_wide_band import candidate_grid
from src.zoo.dfine.pred_strip_head import encode_distribution_candidates
from tools import g5_wide_band
from tools.g5_cache_diagnostic import G5CacheDiagnostic
from tools.g5_wide_band_edge_buckets import EdgeBucketWideBandEvidence, encode_edge_buckets


class EdgeBucketTests(unittest.TestCase):
    def test_four_images_preserve_evidence_and_gradients_with_less_padding(self):
        with setup_model() as (model, _):
            generator = torch.Generator().manual_seed(23)
            feature = torch.randn(4, 2, 12, 14, generator=generator)
            projection = nn.Conv2d(2, 2, 1)
            encoder = nn.Sequential(nn.Conv2d(2, 2, 3, padding=1, groups=2), nn.ReLU(),
                                    nn.Conv2d(2, 2, 1), nn.ReLU())
            fusion = nn.Linear(14, 2)
            # Force one split at 512 edges, two mixed buckets, and two query fallbacks.
            grid = candidate_grid([0.125] * 129 + [0.8, 0.375, 1.0, 0.125, 0.95])
            grid[129:131, (1, 3), ..., 1] *= 0.125
            grid[131, (1, 3), ..., 1] *= 0.125
            valid = torch.ones_like(grid[..., 0], dtype=torch.bool)
            valid[129, :, :, 1] = False
            valid[130, 1] = False
            valid[132, 3, :5] = False
            grid = grid.masked_fill(~valid[..., None], float('nan'))
            image_rows = torch.tensor([0] * 129 + [1, 2, 3, 3, 3])
            parameters = (*projection.parameters(), *encoder.parameters(), *fusion.parameters())
            image_size = (640, 560)
            reference_stats = g5_wide_band.WideBandEvidence(model, 2, image_size=image_size).stats
            edge_stats = EdgeBucketWideBandEvidence(model, image_size=image_size).stats
            weights = torch.randn(len(grid), 4, 33, 2, generator=generator)
            calls, fallback_calls = [], []
            hook = encoder.register_forward_pre_hook(lambda _module, args: calls.append(args[0].shape[-1]))

            def fallback(*args):
                fallback_calls.append(args[1])
                return encode_distribution_candidates(*args)

            def run(encode, stats):
                result = encode(projection(feature), grid, valid, image_rows, encoder, fusion, 2, 5, 32,
                                step_px=2, image_size=image_size, fallback_encode=fallback,
                                stats=stats, wide_chunk_size=128)
                grads = torch.autograd.grad((result * weights).mean(), parameters)
                return result, grads, calls.copy()

            try:
                expected, expected_grads, reference_calls = run(g5_wide_band.encode_wide_band, reference_stats)
                calls.clear()
                actual, actual_grads, edge_calls = run(encode_edge_buckets, edge_stats)
            finally:
                hook.remove()

            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
            torch.testing.assert_close(actual[[131, 133]], expected[[131, 133]], rtol=0, atol=0)
            for a, b in zip(actual_grads, expected_grads):
                torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-7)
            self.assertEqual(reference_calls, [32, 32, 128, 64, 32, 7])
            self.assertEqual(edge_calls, [32, 32, 32, 128, 32, 64, 32, 7])
            self.assertEqual(len(fallback_calls), 2)
            for rows in fallback_calls:
                torch.testing.assert_close(rows, grid[[131, 133]], rtol=0, atol=0)
            for name in ('bucket_queries', 'encoded_points', 'fallback_points', 'fallback_queries'):
                self.assertEqual(edge_stats[name], reference_stats[name])
            self.assertEqual(edge_stats['bucket_edges'], {'32': 524, '64': 2, '128': 2})
            self.assertEqual((reference_stats['padded_points'], edge_stats['padded_points']), (87040, 85760))

    def test_context_preserves_shared_cache_counts_and_restores_on_failure(self):
        with setup_model() as (model, args), torch.inference_mode():
            original_encode = g5_wide_band.encode_wide_band
            with self.assertRaisesRegex(RuntimeError, 'deliberate forward failure'):
                with EdgeBucketWideBandEvidence(model, image_size=(64, 64), collect_stats=False) as evidence, \
                        G5CacheDiagnostic(model, 'shared_evidence') as cache:
                    model(*args)
                    report = evidence.report()
                    self.assertEqual(report['edge_chunk_size'], 512)
                    self.assertEqual(report['bucket_edges'], {'32': 12, '64': 0, '128': 0})
                    self.assertIsNone(report['encoded_points'])
                    layers = cache.report()['layers']
                    for name in ('encode_calls', 'grid_sample_calls', 'strip_encoder_calls', 'edge_fusion_calls'):
                        self.assertEqual([layer[name] for layer in layers], [1, 0, 0, 0, 0, 0])
                    self.assertEqual([layer['evidence_cache_hits'] for layer in layers], [0, 1, 1, 1, 1, 1])
                    model.fail_after_first = True
                    model(*args)
            self.assertIs(g5_wide_band.encode_wide_band, original_encode)
            self.assertNotIn('forward', vars(model))


if __name__ == '__main__':
    unittest.main()
