"""Long sampling training must preserve the tested, untrained C initialization."""
from copy import deepcopy
from pathlib import Path
import unittest

import torch

from tools.prepare_boundary_first_sampling_training import build_config, validated_initialization


class SamplingTrainingExperimentTest(unittest.TestCase):
    def test_long_config_keeps_model_and_changes_only_budget_and_output(self):
        from tools.prepare_boundary_first_sampling import build_config as short_config
        base = dict(DFINETransformer=dict(num_queries=300, num_layers=6, num_points=[3, 6, 3]),
                    DFINECriterion=dict(weight_dict=dict(loss_ddf=0)),
                    DFINEBoundaryScore=dict(query_pool_size=1200, use_boundary_score=True,
                                            query_evidence_dim=32, query_along=3, query_normal=3),
                    HGNetv2=dict(pretrained=True), train_dataloader=dict(total_batch_size=32),
                    val_dataloader=dict(total_batch_size=32))
        output = Path('/tmp/sampling-24ep')
        expected = short_config(base, output)
        expected['epochs'] = 24
        self.assertEqual(build_config(base, output), expected)

    def test_initialization_rejects_trained_or_modified_probe_weights(self):
        original = dict(epoch=36, ema=dict(module={'frontend.weight': torch.ones(2)}),
                        metrics=dict(coco_eval_bbox=[.297011462068]+[.3]*11))
        initial = dict(checkpoint_role='untrained_first_sampling_initialization',
                       new_head_optimization_steps=0, metrics=deepcopy(original['metrics']),
                       ema=dict(module={**original['ema']['module'],
                           'first_sampling_head.projection.weight': torch.zeros(48, 384)}))
        restored = validated_initialization(original, initial)
        self.assertEqual(restored['new_head_optimization_steps'], 0)
        for problem in ('trained', 'nonzero_head', 'modified_C', 'wrong_metrics'):
            bad = deepcopy(initial)
            if problem == 'trained': bad['new_head_optimization_steps'] = 120
            elif problem == 'nonzero_head': bad['ema']['module']['first_sampling_head.projection.weight'][0, 0] = .1
            elif problem == 'modified_C': bad['ema']['module']['frontend.weight'][0] = 0
            else: bad['metrics']['coco_eval_bbox'][0] += .01
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                validated_initialization(original, bad)


if __name__ == '__main__':
    unittest.main()
