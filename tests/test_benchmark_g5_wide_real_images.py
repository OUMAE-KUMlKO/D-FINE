import unittest

from tools import benchmark_g5_wide_real_images as runner


class RealImageBenchmarkTests(unittest.TestCase):
    def test_fixed_indices_and_rotating_measurement_order(self):
        indices = runner.image_indices(548)
        self.assertEqual(len(indices), 16)
        self.assertEqual((indices[0], indices[-1]), (0, 547))
        self.assertEqual({b - a for a, b in zip(indices, indices[1:])}, {36, 37})
        self.assertEqual([runner.measurement_order(index)[0] for index in range(4)],
                         ['original', 'wide_2px', 'edge_2px', 'original'])

    def test_summary_weights_images_equally_and_pairs_before_aggregating(self):
        rows = []
        for latencies in ((100., 80., 72.), (20., 10., 12.)):
            rows.append({'cases': {
                case: {'forward_and_postprocess': {'mean_ms': ms, 'p50_ms': ms - 1}}
                for case, ms in zip(runner.CASES, latencies)
            }})
        summary = runner.summarize(rows)
        self.assertEqual(summary['latency']['wide_2px']['mean_of_image_means_ms'], 45.)
        self.assertEqual(summary['latency']['wide_2px']['median_of_image_p50_ms'], 44.)
        self.assertEqual(summary['paired_improvement_pct']['wide_vs_original']['mean'], 35.)
        self.assertEqual(summary['paired_improvement_pct']['edge_vs_wide']['median'], -5.)


if __name__ == '__main__':
    unittest.main()
