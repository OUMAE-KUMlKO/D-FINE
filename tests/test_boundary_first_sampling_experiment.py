"""The sampling screen preserves C and never inherits trained content weights."""
from copy import deepcopy
from pathlib import Path
import unittest

import torch

from tools.prepare_boundary_first_sampling import build_config, make_initial_checkpoint


class FirstSamplingExperimentTests(unittest.TestCase):
    def test_config_preserves_selection_g5_and_uses_only_sampling_head(self):
        base = dict(DFINETransformer=dict(num_queries=300, num_layers=6, num_points=[3, 6, 3]),
                    DFINECriterion=dict(weight_dict=dict(loss_ddf=0)),
                    DFINEBoundaryScore=dict(query_pool_size=1200, use_boundary_score=True,
                                            query_evidence_dim=32, query_along=3, query_normal=3),
                    HGNetv2=dict(pretrained=True), train_dataloader=dict(total_batch_size=32),
                    val_dataloader=dict(total_batch_size=32))
        before = deepcopy(base)
        result = build_config(base, Path('/tmp/sampling'))
        self.assertEqual(base, before)
        self.assertEqual(result['DFINETransformer'], base['DFINETransformer'])
        self.assertTrue(result['DFINEBoundaryScore']['first_sampling'])
        self.assertFalse(result['DFINEBoundaryScore']['use_query_content'])
        self.assertEqual(result['DFINEBoundaryScore']['first_sampling_max_pixels'], 2.)
        self.assertEqual(result['train_dataloader']['total_batch_size'], 16)
        self.assertEqual(result['epochs'], 4)  # Existing joint_probe schema; actual budget is 120 attempts.

    def test_only_zero_initialized_sampling_weight_may_be_added(self):
        old = {'frontend.weight': torch.ones(2), 'decoder.weight': torch.ones(3)}
        original = dict(epoch=36, ema=dict(module=old),
                        metrics=dict(coco_eval_bbox=[.297011462068]+[.3]*11))
        state = dict(old, **{'first_sampling_head.projection.weight': torch.zeros(48, 384)})
        initial = make_initial_checkpoint(original, state)
        self.assertEqual(initial['metrics'], original['metrics'])
        self.assertEqual(initial['new_head_optimization_steps'], 0)
        for problem in ('nonzero', 'changed_C', 'extra_head', 'missing_C'):
            bad = deepcopy(state)
            if problem == 'nonzero': bad['first_sampling_head.projection.weight'][0, 0] = 1
            elif problem == 'changed_C': bad['decoder.weight'][0] = 2
            elif problem == 'extra_head': bad['frontend.content_head.weight'] = torch.ones(1)
            else: del bad['decoder.weight']
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                make_initial_checkpoint(original, bad)


if __name__ == '__main__':
    unittest.main()
