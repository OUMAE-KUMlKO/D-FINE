"""Local diagnostics for the C-initialized attention reconstruction probe."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch


class AttentionProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'tools/probe_query_attention.py'
        cls.probe = None
        if path.exists():
            spec = importlib.util.spec_from_file_location('attention_probe', path)
            cls.probe = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.probe)

    def module(self):
        self.assertIsNotNone(self.probe, 'The attention diagnostic entry point must exist')
        return self.probe

    def test_content_statistics_uses_original_direction_and_640_predicted_area(self):
        probe = self.module()
        original = torch.tensor([[[3., 4.], [3., 4.], [3., 4.]]])
        reconstructed = original * torch.tensor([1., 1.02, .99])[None, :, None]
        weights = torch.zeros(1, 3, 37)
        weights[..., 0], weights[..., 1:] = .99, .01 / 36
        boxes = torch.tensor([[[.5, .5, .025, .025], [.5, .5, .05, .05],
                               [.5, .5, .1, .1]]])
        result = probe.content_statistics(original, reconstructed, weights, torch.logit(boxes))
        torch.testing.assert_close(result['relative_l2'], torch.tensor([[0., .02, .01]]))
        torch.testing.assert_close(result['cosine_similarity'], torch.ones(1, 3))
        torch.testing.assert_close(result['norm_ratio'], torch.tensor([[1., 1.02, .99]]))
        torch.testing.assert_close(result['boundary_weight'], torch.full((1, 3), .01))
        self.assertEqual(result['predicted_small'].tolist(), [[True, False, False]])

    def test_statistics_reject_nonfinite_content(self):
        probe = self.module()
        value = torch.ones(1, 1, 2)
        changed = value.clone()
        changed[0, 0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            probe.content_statistics(value, changed, torch.ones(1, 1, 37), torch.zeros(1, 1, 4))

    def test_summaries_deduplicate_images_before_query_quantiles(self):
        probe = self.module()
        def record(image_id, values, small):
            return dict(image_id=image_id, statistics=dict(
                relative_l2=torch.tensor(values), cosine_similarity=torch.ones(len(values)),
                norm_ratio=torch.ones(len(values)), boundary_weight=torch.full((len(values),), .01),
                predicted_small=torch.tensor(small)))
        first = record(7, [.01, .03], [True, False])
        second = record(8, [.02, .04], [False, True])
        result = probe.summarize_content_records([[first, second], [first]])
        self.assertEqual(result['unique_images'], 2)
        self.assertEqual(result['duplicate_images_removed'], 1)
        self.assertEqual(result['all']['queries'], 4)
        self.assertEqual(result['predicted_small']['queries'], 2)
        self.assertAlmostEqual(result['all']['relative_l2']['p95'], .0385, places=6)
        self.assertAlmostEqual(result['predicted_small']['relative_l2']['p50'], .025, places=6)

    def test_compatibility_is_separate_from_technical_success(self):
        probe = self.module()
        group = dict(queries=3, relative_l2=dict(p95=.04), cosine_similarity=dict(p05=.999))
        summary = dict(all=group, predicted_small=group)
        baseline = dict(coco_eval_bbox=[.3] * 12)
        changed = dict(coco_eval_bbox=[.3] * 12)
        changed['coco_eval_bbox'][2] -= .0011
        result = probe.assess_compatibility(baseline, changed, summary)
        self.assertFalse(result['compatible'])
        self.assertAlmostEqual(result['delta_pp']['AP75'], -.11)
        self.assertFalse(result['checks']['AP75'])
        self.assertNotIn('passed', result)

    def test_compatibility_thresholds_are_inclusive_for_both_query_groups(self):
        probe = self.module()
        group = dict(queries=3, relative_l2=dict(p95=.05), cosine_similarity=dict(p05=.995))
        metrics = dict(coco_eval_bbox=[.3] * 12)
        changed = dict(coco_eval_bbox=[.299] * 12)
        summary = dict(all=group, predicted_small=dict(group))
        self.assertTrue(probe.assess_compatibility(metrics, changed, summary)['compatible'])
        summary['predicted_small'] = dict(group, relative_l2=dict(p95=.051))
        self.assertFalse(probe.assess_compatibility(metrics, changed, summary)['compatible'])

    def test_empty_predicted_small_group_is_reported_as_unassessed(self):
        probe = self.module()
        group = dict(queries=3, relative_l2=dict(p95=.01), cosine_similarity=dict(p05=1.))
        metrics = dict(coco_eval_bbox=[.3] * 12)
        result = probe.assess_compatibility(metrics, metrics, dict(all=group, predicted_small=dict(queries=0)))
        self.assertFalse(result['compatible'])
        self.assertIn('predicted_small_nonempty', result['checks'])

    def test_wq_zero_gradient_allowed_only_on_first_step(self):
        probe = self.module()
        gradients = dict(query_projection=torch.zeros(2), key_projection=torch.ones(2),
                         value_projection=torch.ones(2), evidence=torch.ones(2))
        report = probe.validate_attention_gradients(gradients, step=0)
        self.assertEqual(report['query_projection'], 0.)
        with self.assertRaisesRegex(AssertionError, 'query_projection'):
            probe.validate_attention_gradients(gradients, step=1)
        gradients['query_projection'] = torch.ones(2)
        self.assertGreater(probe.validate_attention_gradients(gradients, step=1)['query_projection'], 0)

    def test_evidence_and_key_gradients_must_open_on_first_step(self):
        probe = self.module()
        for name in ('key_projection', 'value_projection', 'evidence'):
            gradients = {key: torch.ones(2) for key in
                         ('query_projection', 'key_projection', 'value_projection', 'evidence')}
            gradients[name] = torch.zeros(2)
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                probe.validate_attention_gradients(gradients, step=0)

    def test_hook_collects_real_frontend_content_with_current_image_ids(self):
        from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd
        from tests.test_query_content_spatial import spatial_case

        probe = self.module()
        _, run, _ = spatial_case()
        model = BoundaryScoreFrontEnd(hidden_dim=16, num_classes=4, pool_size=360,
                                      evidence_dim=8, use_query_content=True, content_attention=True)
        diagnostics = probe.ContentDiagnostics(SimpleNamespace(image_ids=[71, 72]))
        diagnostics.enabled = True
        handle = model.register_forward_hook(diagnostics)
        try:
            with torch.no_grad():
                run(model)
        finally:
            handle.remove()
        self.assertFalse(diagnostics.errors)
        self.assertEqual([item['image_id'] for item in diagnostics.records], [72])
        self.assertEqual(probe.summarize_content_records([diagnostics.records])['all']['queries'], 300)

    def test_cli_failure_saves_report_and_exits_nonzero(self):
        probe = self.module()
        with tempfile.TemporaryDirectory() as root:
            Path(root, 'manifest.json').write_text(json.dumps(dict(checkpoint='/wrong/source.pth')))
            result = subprocess.run([sys.executable, str(Path(probe.__file__)), '--mode', 'preflight',
                                     '--experiment-root', root], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            report = json.loads(Path(root, 'preflight.json').read_text())
            self.assertFalse(report['passed'])
            self.assertIn('archived C checkpoint', report['error'])


if __name__ == '__main__':
    unittest.main()
