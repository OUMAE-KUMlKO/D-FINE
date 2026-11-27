"""Trained feature-V attention diagnostics use ON contents and unique images."""
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest

import torch

from tests import test_query_attention_feature_value as feature_fixture
from tools import evaluate_query_content_ablation as evaluator


class CheckpointComponentTests(unittest.TestCase):
    def checkpoint(self, directory):
        path = Path(directory) / 'last.pth'
        torch.save(dict(model={'weight': torch.tensor([[2.]])},
                        ema={'module': {'weight': torch.tensor([[3.]])}},
                        metrics={'coco_eval_bbox': [.3] * 12}, epoch=79), path)
        return path

    def test_raw_load_uses_model_and_does_not_compare_against_ema_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            model = torch.nn.Linear(1, 1, bias=False)
            loaded = evaluator.load_component(model, self.checkpoint(directory), 'model')
        self.assertEqual(model.weight.item(), 2.)
        self.assertEqual(loaded['component'], 'model')
        self.assertEqual(loaded['epoch'], 79)
        self.assertTrue(loaded['strict_load'])
        self.assertFalse(loaded['reproduction_required'])
        self.assertIsNone(loaded['expected_metrics'])
        result = evaluator.enabled_metric_report({'coco_eval_bbox': [.5] * 12}, loaded)
        self.assertIsNone(result['enabled_matches_checkpoint'])
        self.assertIsNone(result['enabled_metric_deviations'])

    def test_default_ema_load_and_all_twelve_metric_reproduction_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            model = torch.nn.Linear(1, 1, bias=False)
            loaded = evaluator.load_component(model, self.checkpoint(directory))
        self.assertEqual(model.weight.item(), 3.)
        self.assertEqual(loaded['component'], 'ema.module')
        self.assertTrue(loaded['reproduction_required'])
        enabled = {'coco_eval_bbox': [.3] * 12}
        self.assertTrue(evaluator.enabled_metric_report(enabled, loaded)['enabled_matches_checkpoint'])
        enabled['coco_eval_bbox'][-1] += .01
        self.assertFalse(evaluator.enabled_metric_report(enabled, loaded)['enabled_matches_checkpoint'])

    def test_raw_requires_complete_state_and_finite_evaluation_metrics(self):
        model = torch.nn.Linear(1, 1, bias=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.pth'
            torch.save({'ema': {'module': model.state_dict()}}, path)
            with self.assertRaisesRegex(ValueError, 'model state'):
                evaluator.load_component(model, path, 'model')
            torch.save({'model': {}}, path)
            with self.assertRaises(RuntimeError):
                evaluator.load_component(model, path, 'model')
            with self.assertRaises(ValueError):
                evaluator.load_component(model, path, 'typo')
        for values in ([.3] * 11, [float('nan')] * 12):
            with self.assertRaises(ValueError):
                evaluator.enabled_metric_report({'coco_eval_bbox': values},
                                                {'reproduction_required': False})


class TrainedAttentionAblationTests(unittest.TestCase):
    def case(self):
        frontend, run, _ = feature_fixture.FeatureValueAttentionTest().make_frontend()
        return SimpleNamespace(frontend=frontend), run

    def test_records_only_on_and_preserves_off_selection_and_model_state(self):
        model, run = self.case()
        loader = SimpleNamespace(image_ids=[7])
        probe = evaluator.make_attention_diagnostics(model, loader, 'content')
        state = {key: value.clone() for key, value in model.frontend.state_dict().items()}
        handle = model.frontend.register_forward_hook(probe)
        try:
            probe.enabled = True
            on = run(model.frontend)
            probe.enabled = False
            with evaluator.disabled_branch(model, 'content'):
                off = run(model.frontend)
        finally:
            handle.remove()
        self.assertFalse(probe.errors)
        self.assertEqual(len(probe.records), 1)
        self.assertEqual(probe.records[0]['image_id'], 7)
        for key in ('boxes_unact', 'enc_logits'):
            torch.testing.assert_close(on[key], off[key], rtol=0, atol=0)
        torch.testing.assert_close(off['content'], on['pool']['content_original'], rtol=0, atol=0)
        self.assertGreater((on['content']-off['content']).abs().sum(), 0)
        for key, value in state.items():
            torch.testing.assert_close(model.frontend.state_dict()[key], value, rtol=0, atol=0)

    def test_summary_deduplicates_padding_and_includes_real_boundary_mass(self):
        model, run = self.case()
        loader = SimpleNamespace(image_ids=[7])
        probe = evaluator.make_attention_diagnostics(model, loader, 'content')
        probe.enabled = True
        probe(None, (), run(model.frontend))
        first = dict(records=probe.records, errors=[], expected_images=1)
        second = dict(records=[dict(probe.records[0], image_id=8), probe.records[0]],
                      errors=[], expected_images=2)
        result = evaluator.summarize_attention_diagnostics([first, second], expected_unique=2)
        self.assertEqual(result['unique_images'], 2)
        self.assertEqual(result['duplicate_images_removed'], 1)
        self.assertEqual(result['all']['queries'], 600)
        self.assertIn('predicted_small', result)
        self.assertAlmostEqual(result['all']['boundary_weight']['p50'], .01, places=6)
        self.assertGreater(result['all']['relative_l2']['p50'], 0)
        self.assertIn('cosine_similarity', result['all'])
        self.assertIn('norm_ratio', result['all'])

    def test_rejects_wrong_mode_and_incomplete_or_failed_diagnostics(self):
        model, _ = self.case()
        loader = SimpleNamespace(image_ids=[])
        with self.assertRaises(ValueError):
            evaluator.make_attention_diagnostics(model, loader, 'spatial')
        model.frontend.content_attention_value_source = 'evidence'
        with self.assertRaises(ValueError):
            evaluator.make_attention_diagnostics(model, loader, 'content')
        for item in (dict(records=[], errors=['bad'], expected_images=0),
                     dict(records=[], errors=[], expected_images=1)):
            with self.assertRaises(RuntimeError):
                evaluator.summarize_attention_diagnostics([item], expected_unique=1)


if __name__ == '__main__':
    unittest.main()
