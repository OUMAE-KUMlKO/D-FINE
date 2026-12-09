import importlib
import importlib.util
from copy import deepcopy
import unittest

import torch


class QueryBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.benchmark_query_variants'),
                             'The isolated inference benchmark entry is missing')
        self.entry = importlib.import_module('tools.benchmark_query_variants')

    def test_checkpoint_component_is_explicit_and_metadata_must_match(self):
        raw = {'a': torch.tensor(-1.), 'b': torch.tensor(-2.)}
        ema = {'a': torch.tensor(1.), 'b': torch.tensor(2.)}
        checkpoint = dict(model=raw, ema=dict(module=ema), completed_epochs=88)
        spec = dict(component='ema.module', expected_state_tensors=2,
                    expected_checkpoint_metadata={'completed_epochs': 88})
        self.assertIs(self.entry.select_state(checkpoint, spec), ema)
        with self.assertRaises(ValueError):
            self.entry.select_state(checkpoint, dict(spec, expected_state_tensors=3))
        with self.assertRaises(ValueError):
            self.entry.select_state(checkpoint, dict(spec,
                expected_checkpoint_metadata={'completed_epochs': 80}))
        with self.assertRaises(ValueError):
            self.entry.select_state(checkpoint, dict(spec, component='ema.missing'))

    def test_reported_fps_uses_reciprocal_mean_latency(self):
        result = self.entry.summarize_ms([1., 3.])
        self.assertEqual(result['mean_ms'], 2.)
        self.assertEqual(result['fps'], 500.)
        self.assertEqual(result['p50_ms'], 2.)
        self.assertAlmostEqual(result['p90_ms'], 2.8)
        self.assertEqual(result['samples'], 2)
        for values in ([], [0.], [-1.], [float('nan')], [float('inf')]):
            with self.assertRaises(ValueError): self.entry.summarize_ms(values)

    def test_shared_checkpoint_cannot_run_without_matching_cache_mode(self):
        checkpoint = dict(ema=dict(module={'a': torch.tensor(1.)}),
                          cache_mode='shared_evidence')
        spec = dict(component='ema.module', expected_state_tensors=1)
        with self.assertRaises(ValueError):
            self.entry.select_state(checkpoint, spec)
        self.entry.select_state(checkpoint, dict(spec, cache_mode='shared_evidence'))
        with self.assertRaises(ValueError):
            self.entry.select_state(checkpoint, dict(spec, cache_mode='fixed_grid'))

    def test_shared_counts_require_reuse_and_all_six_readouts(self):
        first = dict(head_calls=2, grid_builds=2, grid_cache_hits=0,
            projection_calls=2, projection_skips=0, encode_calls=2,
            evidence_cache_hits=0, grid_sample_calls=20, strip_encoder_calls=20,
            edge_fusion_calls=20, query_projection_calls=2, score_head_calls=2)
        later = dict(head_calls=2, grid_builds=0, grid_cache_hits=2,
            projection_calls=0, projection_skips=2, encode_calls=0,
            evidence_cache_hits=2, grid_sample_calls=0, strip_encoder_calls=0,
            edge_fusion_calls=0, query_projection_calls=2, score_head_calls=2)
        report = dict(mode='shared_evidence', forwards=2,
                      layers=[first]+[dict(later) for _ in range(5)])
        self.entry.validate_shared_counts(report, forwards=2, chunks_per_forward=10)
        for layer, counter, value in ((0, 'encode_calls', 1), (0, 'grid_builds', 1),
                (0, 'grid_sample_calls', 2), (1, 'evidence_cache_hits', 0),
                (1, 'encode_calls', 2), (5, 'query_projection_calls', 0),
                (5, 'score_head_calls', 0)):
            broken = deepcopy(report)
            broken['layers'][layer][counter] = value
            with self.assertRaises(ValueError):
                self.entry.validate_shared_counts(broken, forwards=2, chunks_per_forward=10)
        with self.assertRaises(ValueError):
            self.entry.validate_shared_counts(report, forwards=3, chunks_per_forward=10)

    def test_prediction_check_rejects_wrong_query_count_and_nonfinite_values(self):
        output = dict(pred_boxes=torch.zeros(1, 300, 4), pred_logits=torch.zeros(1, 300, 10))
        self.entry.validate_predictions(output)
        with self.assertRaises(ValueError):
            self.entry.validate_predictions(dict(output, pred_boxes=torch.zeros(1, 100, 4)))
        output['pred_logits'][0, 0, 0] = float('nan')
        with self.assertRaises(ValueError): self.entry.validate_predictions(output)


if __name__ == '__main__':
    unittest.main()
