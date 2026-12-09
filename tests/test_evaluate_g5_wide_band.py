from pathlib import Path
import tempfile
import unittest

import torch

from tools import evaluate_g5_wide_band as runner


def timing(step_px, mean, passed=True):
    return dict(step_px=step_px, wide_chunk_size=128 if step_px else None, passed=passed,
                forward_and_postprocess=dict(mean_ms=mean))


class WideBandRunnerTests(unittest.TestCase):
    def test_selects_fastest_valid_wide_against_faster_baseline(self):
        results = dict(baseline_begin=timing(None, 60), baseline_end=timing(None, 56),
                       wide_1=timing(1, 52), wide_2=timing(2, 53),
                       wide_8_3=timing(8/3, 50, passed=False))
        selected = runner.select_step(results)
        self.assertEqual(selected['step_px'], 1)
        self.assertEqual(selected['wide_chunk_size'], 128)
        self.assertEqual(selected['reference_baseline'], 'baseline_end')
        self.assertAlmostEqual(selected['latency_reduction_pct'], 100 * (56 - 52) / 56)

    def test_evaluation_inherits_selected_chunk_and_rejects_accidental_override(self):
        with tempfile.TemporaryDirectory() as directory:
            selection_file = Path(directory) / 'selected.json'
            selection_file.write_text('{"step_px": 2, "wide_chunk_size": 128}')
            self.assertEqual(runner.evaluation_case(selection_file, None, None), (2, 128))
            self.assertEqual(runner.evaluation_case(selection_file, 1., 32), (1., 32))
            with self.assertRaisesRegex(ValueError, 'selected wide chunk'):
                runner.evaluation_case(selection_file, None, 32)

    def test_evaluation_accepts_original_selection_without_chunk(self):
        with tempfile.TemporaryDirectory() as directory:
            selection_file = Path(directory) / 'selected.json'
            selection_file.write_text('{"step_px": 2}')
            self.assertEqual(runner.evaluation_case(selection_file, None, None), (2, 32))

    def test_feature_difference_is_descriptive_and_recovery_is_exact(self):
        original = torch.tensor([1., 2.])
        changed = original * 2
        compared = runner.tensor_difference(original, changed, feature=True)
        self.assertAlmostEqual(compared['relative_rmse'], 1.)
        self.assertAlmostEqual(compared['cosine_similarity'], 1., places=6)
        self.assertEqual(compared['mean_abs'], 1.5)
        self.assertEqual(compared['max_abs'], 2.)
        self.assertFalse(compared['exact'])
        self.assertTrue(runner.tensor_difference(original, original.clone())['exact'])
        with self.assertRaisesRegex(ValueError, 'finite'):
            runner.tensor_difference(original, torch.tensor([1., float('nan')]))

    def test_cache_allows_new_first_layer_chunk_count_only(self):
        shared = dict(head_calls=2, query_projection_calls=2, score_head_calls=2)
        first = dict(shared, grid_builds=2, grid_cache_hits=0, projection_calls=2,
                     projection_skips=0, encode_calls=2, evidence_cache_hits=0,
                     grid_sample_calls=14, strip_encoder_calls=14, edge_fusion_calls=14)
        cached = dict(shared, grid_builds=0, grid_cache_hits=2, projection_calls=0,
                      projection_skips=2, encode_calls=0, evidence_cache_hits=2,
                      grid_sample_calls=0, strip_encoder_calls=0, edge_fusion_calls=0)
        report = dict(mode='shared_evidence', forwards=2,
                      layers=[first] + [cached.copy() for _ in range(5)])
        runner.validate_cache(report, forwards=2)
        report['layers'][4]['grid_sample_calls'] = 1
        with self.assertRaisesRegex(ValueError, 'layer 4.*grid_sample_calls'):
            runner.validate_cache(report, forwards=2)


if __name__ == '__main__':
    unittest.main()
