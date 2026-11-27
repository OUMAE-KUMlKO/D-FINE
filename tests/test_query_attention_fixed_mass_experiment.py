"""Fixed-mass training starts from the identical fresh V256 initialization."""
from copy import deepcopy
from pathlib import Path
import unittest

import torch

from tools.prepare_query_attention_feature_value import (
    build_config, validate_probe_reports, validate_fixed_initialization, result_summary,
)


class FixedMassExperimentTests(unittest.TestCase):
    def test_config_only_adds_the_fixed_mass_setting(self):
        base = dict(DFINETransformer=dict(num_queries=300, num_layers=6),
                    DFINECriterion=dict(weight_dict=dict(loss_ddf=0)),
                    DFINEBoundaryScore=dict(query_pool_size=1200), HGNetv2=dict(pretrained=True),
                    train_dataloader=dict(total_batch_size=16), val_dataloader=dict(total_batch_size=32))
        old = build_config(base, Path('/tmp/fixed'))
        new = build_config(base, Path('/tmp/fixed'), fixed_mass=.01)
        self.assertEqual(new['DFINEBoundaryScore'].pop('content_attention_fixed_mass'), .01)
        self.assertEqual(new, old)
        with self.assertRaises(ValueError):
            build_config(base, Path('/tmp/fixed'), fixed_mass=.1)

    def test_fixed_mass_must_be_measured_by_both_probe_reports(self):
        p = dict(passed=True, attention_value_source='feature', attention_fixed_mass=.01)
        e = dict(passed=True, compatible=True, original_c_matches_checkpoint=True,
                 attention_value_source='feature', attention_fixed_mass=.01,
                 all_selected_indices_equal=True, all_reference_boxes_equal=True,
                 all_candidate_logits_equal=True)
        validate_probe_reports(p, e, expected_fixed_mass=.01)
        for report in (p, e):
            report['attention_fixed_mass'] = None
            with self.assertRaises(ValueError):
                validate_probe_reports(p, e, expected_fixed_mass=.01)
            report['attention_fixed_mass'] = .01

    def test_initialization_rejects_trained_states_changed_weights_or_metrics(self):
        ref = dict(checkpoint_role='untrained_attention_initialization', new_head_optimization_steps=0,
                   attention_value_source='feature', ema={'module': {'weight': torch.ones(2)}},
                   metrics={'coco_eval_bbox': [.3]*12})
        validate_fixed_initialization(ref, ref)
        for mode in ('weight', 'metric', 'trained'):
            a, b = deepcopy(ref), deepcopy(ref)
            if mode == 'weight': a['ema']['module']['weight'][0] = 2
            elif mode == 'metric': a['metrics']['coco_eval_bbox'][2] += .001
            else: b['new_head_optimization_steps'] = 1
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                validate_fixed_initialization(a, b)

    def test_summary_requires_correct_mass_metadata(self):
        metrics = {'coco_eval_bbox': [.3]*12}
        rows = [dict(completed_epochs=i+1, metrics=metrics) for i in range(10)]
        status = dict(status='completed', completed_epochs=10, optimizer_updates=4040,
                      ema_updates=4040, attempted_updates=4040, skipped_updates=0,
                      content_attention=True, content_attention_value_source='feature')
        self.assertFalse(result_summary(status, rows, metrics, metrics, metrics, fixed_mass=.01)['protocol_passed'])
        status['content_attention_fixed_mass'] = .01
        self.assertTrue(result_summary(status, rows, metrics, metrics, metrics, fixed_mass=.01)['protocol_passed'])


if __name__ == '__main__':
    unittest.main()
