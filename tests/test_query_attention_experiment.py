"""Guard the exact archived C initialization used by the attention probe."""
import unittest

from tools.prepare_query_attention import checkpoint_info


class AttentionExperimentTests(unittest.TestCase):
    def source(self):
        return dict(epoch=36, ema={'module': {'frontend.projection.weight': object()}},
                    metrics={'coco_eval_bbox': [.29701146206792567] + [.2] * 11})

    def test_requires_archived_c_ema_without_old_content(self):
        for change in ('epoch', 'old_head', 'metrics', 'ema'):
            source = self.source()
            if change == 'epoch':
                source['epoch'] = 2
            elif change == 'old_head':
                source['ema']['module']['frontend.content_head.weight'] = object()
            elif change == 'metrics':
                source['metrics']['coco_eval_bbox'][0] = .296549
            else:
                del source['ema']
            with self.subTest(change=change), self.assertRaises(ValueError):
                checkpoint_info(source)

    def test_reports_source_metrics_without_relabelling_the_reconstruction(self):
        source = self.source()
        result = checkpoint_info(source)
        self.assertEqual(result['source_epoch'], 36)
        self.assertEqual(result['expected_metrics'], source['metrics'])
        self.assertNotIn('reconstruction_metrics', result)


if __name__ == '__main__':
    unittest.main()
