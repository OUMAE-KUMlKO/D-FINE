"""The feature-V screen keeps archived C and requires measured compatibility."""
from copy import deepcopy
from pathlib import Path
import unittest

from tools.prepare_query_attention_feature_value import build_config, validate_probe_reports, result_summary


class FeatureValueExperimentTests(unittest.TestCase):
    def test_only_feature_value_and_ten_epoch_protocol_are_enabled(self):
        base = dict(DFINETransformer=dict(num_queries=300, num_layers=6),
                    DFINECriterion=dict(weight_dict=dict(loss_ddf=0)),
                    DFINEBoundaryScore=dict(query_pool_size=1200), HGNetv2=dict(pretrained=True),
                    train_dataloader=dict(total_batch_size=48), val_dataloader=dict(total_batch_size=64))
        before = deepcopy(base)
        result = build_config(base, Path('/tmp/feature-value'))
        self.assertEqual(base, before)
        self.assertEqual(result['epochs'], 10)
        self.assertEqual(result['train_dataloader']['total_batch_size'], 16)
        self.assertEqual(result['val_dataloader']['total_batch_size'], 32)
        self.assertEqual(result['DFINEBoundaryScore']['content_attention_value_source'], 'feature')
        self.assertFalse(result['DFINEBoundaryScore']['detach_content_evidence'])
        self.assertEqual(result['DFINEBoundaryScore']['selection_penalty'], 0.)
        self.assertFalse(result['HGNetv2']['pretrained'])
        self.assertEqual(result['output_dir'], '/tmp/feature-value/results/attention')

    def test_failed_incompatible_or_wrong_source_probe_cannot_train(self):
        preflight = dict(passed=True, attention_value_source='feature')
        evaluation = dict(passed=True, compatible=True, original_c_matches_checkpoint=True,
                          attention_value_source='feature', all_selected_indices_equal=True,
                          all_reference_boxes_equal=True, all_candidate_logits_equal=True)
        validate_probe_reports(preflight, evaluation)
        for where, key, value in [('preflight', 'passed', False),
                                  ('preflight', 'attention_value_source', 'evidence'),
                                  ('evaluation', 'compatible', False),
                                  ('evaluation', 'original_c_matches_checkpoint', False),
                                  ('evaluation', 'all_selected_indices_equal', False),
                                  ('evaluation', 'all_reference_boxes_equal', False),
                                  ('evaluation', 'all_candidate_logits_equal', False)]:
            p, e = deepcopy(preflight), deepcopy(evaluation)
            (p if where == 'preflight' else e)[key] = value
            with self.subTest(where=where, key=key), self.assertRaises(ValueError):
                validate_probe_reports(p, e)

    def test_final_epoch_is_primary_and_skips_invalidate_protocol(self):
        initial = {'coco_eval_bbox': [.297] * 12}
        previous = {'coco_eval_bbox': [.298] * 12}
        rows = [dict(completed_epochs=i+1, metrics={'coco_eval_bbox': [.30-i*.001]*12})
                for i in range(10)]
        status = dict(status='completed', completed_epochs=10, optimizer_updates=4040,
                      ema_updates=4040, attempted_updates=4040, skipped_updates=0,
                      content_attention=True, content_attention_value_source='feature')
        result = result_summary(status, rows, initial, previous, initial)
        self.assertTrue(result['protocol_passed'])
        self.assertEqual(result['primary']['epoch'], 10)
        self.assertEqual(result['best']['epoch'], 1)
        self.assertAlmostEqual(result['primary']['minus_old_qkv_epoch10_pp'][0], -.7)
        status['skipped_updates'] = 1
        self.assertFalse(result_summary(status, rows, initial, previous, initial)['protocol_passed'])


if __name__ == '__main__':
    unittest.main()
