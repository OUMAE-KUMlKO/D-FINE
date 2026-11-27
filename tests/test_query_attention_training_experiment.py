"""Paired training preserves C state and the measured non-identity attention start."""
from copy import deepcopy
from pathlib import Path
import unittest

import torch

from tools.prepare_query_attention_training import build_group_configs, make_attention_checkpoint


class AttentionTrainingExperimentTests(unittest.TestCase):
    def test_configs_only_change_content_and_output_with_same_budget(self):
        base = dict(epochs=80, train_dataloader=dict(total_batch_size=16),
                    val_dataloader=dict(total_batch_size=32),
                    DFINEBoundaryScore=dict(use_query_content=True, content_attention=True,
                        content_query_conditioned=False, content_spatial_mode='none',
                        content_spatial_residual=False, query_conditioned=False,
                        detach_content_evidence=False))
        before = deepcopy(base)
        configs = build_group_configs(base, Path('/tmp/attention-training'))
        a, c = [deepcopy(configs[group]) for group in ('attention', 'C')]
        self.assertEqual(a['epochs'], 24)
        self.assertEqual(a['train_dataloader']['total_batch_size'], 16)
        for key in ('use_query_content', 'content_attention'):
            self.assertTrue(a['DFINEBoundaryScore'].pop(key))
            self.assertFalse(c['DFINEBoundaryScore'].pop(key))
        self.assertNotEqual(a.pop('output_dir'), c.pop('output_dir'))
        self.assertEqual(a, c)
        self.assertEqual(base, before)

    def test_new_head_only_and_metrics_are_its_measured_initial_values(self):
        key = 'frontend.content_head.value_projection.weight'
        original = dict(epoch=36, ema={'module': {'frontend.projection.weight': torch.ones(2)}},
                        metrics={'coco_eval_bbox': [.29701146206792567] + [.2]*11})
        state = {**original['ema']['module'], key: torch.randn(3, 2)}
        initial = {'coco_eval_bbox': [.2970948029183588] + [.21]*11}
        result = make_attention_checkpoint(original, state, initial, [key])
        self.assertEqual(result['metrics'], initial)
        self.assertNotEqual(result['metrics'], original['metrics'])
        self.assertEqual(result['new_head_optimization_steps'], 0)
        self.assertNotIn('optimizer', result)
        self.assertNotIn('scaler', result)
        self.assertEqual(set(result['ema']['module']), set(state))
        for change in ('old_weight', 'old_head', 'wrong_new_key'):
            c, s = deepcopy(original), deepcopy(state)
            if change == 'old_weight': s['frontend.projection.weight'][0] = 2
            elif change == 'old_head': c['ema']['module'][key] = torch.ones(3, 2)
            else: s['unrelated.weight'] = torch.ones(1)
            with self.subTest(change=change), self.assertRaises(ValueError):
                make_attention_checkpoint(c, s, initial, [key])


if __name__ == '__main__':
    unittest.main()
