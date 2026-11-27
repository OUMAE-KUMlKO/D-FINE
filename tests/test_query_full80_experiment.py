"""Both full runs share a backbone-only start and the same native 80-epoch protocol."""
from copy import deepcopy
from pathlib import Path
import unittest

import torch

from tools.prepare_query_full80 import build_configs, check_shared_initialization


class Full80ExperimentTests(unittest.TestCase):
    def base(self):
        return dict(epochs=80, model='DFINEAllLayerStrip',
                    DFINETransformer=dict(num_queries=300, num_layers=6, num_points=[3,6,3]),
                    DFINECriterion=dict(weight_dict=dict(loss_ddf=0)),
                    HGNetv2=dict(name='B4', pretrained=True),
                    train_dataloader=dict(total_batch_size=32), val_dataloader=dict(total_batch_size=32),
                    optimizer=dict(type='AdamW', lr=2.5e-4),
                    scaler=dict(type='GradScaler', init_scale=1024))

    def test_variants_preserve_native_optimization_and_only_backbone_loading(self):
        base = self.base()
        options = dict(query_pool_size=1200, use_boundary_score=True)
        result = build_configs(base, options, Path('/tmp/full80'))
        for key, cfg in result.items():
            self.assertEqual(cfg['epochs'], 80)
            self.assertTrue(cfg['HGNetv2']['pretrained'])
            self.assertIsNone(cfg['resume'])
            self.assertIsNone(cfg['tuning'])
            self.assertEqual(cfg['optimizer'], base['optimizer'])
            self.assertEqual(cfg['train_dataloader']['total_batch_size'], 16)
            self.assertEqual(cfg['DFINEBoundaryScore']['first_sampling'], key == 'sampling')
            self.assertEqual(cfg['DFINEBoundaryScore']['use_query_content'], key == 'v256')
            self.assertTrue(cfg['DFINEBoundaryScore']['use_boundary_score'])
        self.assertEqual(result['v256']['DFINEBoundaryScore']['content_attention_value_source'], 'feature')
        self.assertEqual(result['sampling']['DFINEBoundaryScore']['content_attention_value_source'], 'evidence')
        self.assertIsNone(result['v256']['DFINEBoundaryScore']['content_attention_fixed_mass'])
        self.assertFalse(result['v256']['DFINEBoundaryScore']['detach_content_evidence'])
        self.assertNotIn('DFINEBoundaryScore', base)

    def test_shared_weights_must_be_identical_and_only_intended_heads_may_differ(self):
        a = {'decoder.weight':torch.ones(2), 'frontend.weight':torch.ones(2),
             'first_sampling_head.projection.weight':torch.zeros(2)}
        b = {'decoder.weight':torch.ones(2), 'frontend.weight':torch.ones(2),
             'frontend.content_head.value_projection.weight':torch.ones(2)}
        self.assertEqual(check_shared_initialization(a,b), 2)
        for problem in ('changed_shared', 'missing_shared', 'unknown_extra'):
            bad = deepcopy(b)
            if problem == 'changed_shared': bad['decoder.weight'][0] = 0
            elif problem == 'missing_shared': del bad['frontend.weight']
            else: bad['different_head.weight'] = torch.ones(2)
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                check_shared_initialization(a,bad)


if __name__ == '__main__':
    unittest.main()
