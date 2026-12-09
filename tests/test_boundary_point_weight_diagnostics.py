"""CPU checks for weight-only interventions, metric provenance, and real captures."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from tests.test_evaluate_boundary_first_sampling import snapshot
from tools import evaluate_boundary_point_weight as evaluation
from tools import probe_boundary_point_weight as probe


def weight_snapshot():
    result = snapshot()
    result['enc_logits'] = torch.ones(1, 2, 4)
    result['original_attention_weights'] = result['attention_weights'].clone()
    result['weight_bias'] = torch.zeros(1, 2, 8, 3)
    result['first_weight_bias'] = result['weight_bias'].clone()
    result['delta_pixels'][..., 0] = .75
    result['locations'][..., :3, 0] += .75 / 640
    return result


class BoundaryPointWeightDiagnosticsTests(unittest.TestCase):
    def test_off_retains_sampling_and_only_three_weights_may_change(self):
        on, off = weight_snapshot(), weight_snapshot()
        on['weight_bias'][..., 0] = 1.
        on['first_weight_bias'] = on['weight_bias'].clone()
        old = on['attention_weights'][..., :3]
        on['attention_weights'][..., :3] = torch.softmax(on['weight_bias'], -1) * old.sum(-1, keepdim=True)
        checks, values = evaluation.compare_point_weights(on, off, (320, 640))
        self.assertTrue(all(checks.values()), checks)
        self.assertNotIn('off_delta_zero', checks)
        self.assertGreater(float(values['conditional_probability_mean_abs_change'].sum()), 0.)
        self.assertTrue(torch.equal(on['locations'], off['locations']))
        for key in ('locations', 'original_attention_weights', 'delta_pixels'):
            broken = deepcopy(on)
            broken[key].flatten()[0] += .01
            checks, _ = evaluation.compare_point_weights(broken, off, (320, 640))
            self.assertFalse(all(checks.values()), key)
        on['attention_weights'][..., 3] += .001
        checks, _ = evaluation.compare_point_weights(on, off, (320, 640))
        self.assertFalse(checks['on_other_level_weights_unchanged'])

    def test_mass_drift_is_rejected_in_fp32_and_amp(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            original = torch.full((1, 2, 8, 12), 1 / 12, dtype=dtype)
            changed = original.clone()
            checks, values = probe.weight_invariants(original, changed, torch.zeros(1, 2, 8, 3), 1)
            self.assertTrue(all(checks.values()), (dtype, checks))
            self.assertEqual(values['mass_max_abs_error'], 0.)
            changed[:, 1:, :, 0] += .02
            checks, _ = probe.weight_invariants(original, changed, torch.zeros(1, 2, 8, 3), 1)
            self.assertFalse(checks['stride8_mass_conserved'])
            changed = original.clone()
            changed[:, :1, :, 0] += .01
            checks, _ = probe.weight_invariants(original, changed, torch.zeros(1, 2, 8, 3), 1)
            self.assertFalse(checks['dn_weights_unchanged'])

    def test_source_enabled_metrics_and_correct_component_targets(self):
        reference = dict(passed=True, checkpoint_load=dict(epoch=83, component='ema.module'),
            enabled_matches_checkpoint=True, enabled_metrics={'coco_eval_bbox': [.3] * 12},
            disabled_metrics={'coco_eval_bbox': [.2] * 12})
        self.assertEqual(evaluation.reference_enabled_metrics(reference), reference['enabled_metrics'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'last.pth'
            model = nn.Linear(1, 1, bias=False)
            torch.save(dict(model={'weight': torch.ones(1, 1)}, ema={'module': {'weight': torch.zeros(1, 1)}},
                raw_metrics={'coco_eval_bbox': [.2] * 12}, metrics={'coco_eval_bbox': [.3] * 12}, epoch=87), path)
            self.assertEqual(evaluation.load_component(model, path, 'model')['expected_metrics']['coco_eval_bbox'], [.2] * 12)
            self.assertEqual(evaluation.load_component(model, path, 'ema')['expected_metrics']['coco_eval_bbox'], [.3] * 12)
        reference['sampling_scale'] = 2.
        with self.assertRaises(ValueError):
            evaluation.reference_enabled_metrics(reference)

    def test_distribution_reports_centered_bias_saturation_and_mass(self):
        bias = torch.tensor([[[[2., 0., -2.]]]])
        original = torch.tensor([[[[.1, .2, .3]]]])
        changed = torch.tensor([[[[.2, .2, .2]]]])
        report = evaluation.summarize_point_weights([
            evaluation.point_weight_statistics(bias, original, changed)])
        self.assertAlmostEqual(report['bias_centered']['mean_absolute'], 4 / 3)
        self.assertAlmostEqual(report['bias']['saturation_fraction_abs_ge_1_9'], 2 / 3)
        self.assertAlmostEqual(report['stride8_mass']['mean'], .6, places=6)
        self.assertEqual(sum(report['stride8_mass']['histogram_counts']), 1)
        self.assertAlmostEqual(report['conditional_probability_mean_absolute_change'], 1 / 9, places=6)

    def test_localization_gradient_precheck_covers_three_stages(self):
        weight = torch.ones(2, requires_grad=True)
        losses = {key: weight.square().sum() for key in (
            'loss_bbox_pre', 'loss_giou_pre', 'loss_bbox_aux_0', 'loss_giou_aux_0', 'loss_bbox', 'loss_giou')}
        class Scaler:
            def scale(self, value): return value * 128
            def get_scale(self): return 128
        report = probe.localization_gradient_report(losses, weight, Scaler())
        self.assertEqual(set(report), {'pre_boxes', 'first_g5', 'final'})
        self.assertTrue(all(value['norm'] > 0 for value in report.values()))
        losses['loss_bbox_pre'] = losses['loss_giou_pre'] = weight.sum() * 0
        with self.assertRaises(AssertionError):
            probe.localization_gradient_report(losses, weight, Scaler())

    def test_real_model_initial_identity_and_fixed_pair_capture(self):
        from tests.test_boundary_first_sampling import Pyramid
        from src.zoo.dfine.boundary_score import DFINEBoundaryScore
        from src.zoo.dfine.dfine_decoder import DFINETransformer
        from src.zoo.dfine.matcher import HungarianMatcher

        torch.manual_seed(41)
        decoder = DFINETransformer(num_classes=4, hidden_dim=16, num_queries=300, feat_channels=[16] * 3,
            feat_strides=[8, 16, 32], num_levels=3, num_layers=6, nhead=8, num_points=[3, 6, 3],
            dim_feedforward=32, num_denoising=4)
        model = DFINEBoundaryScore(nn.Identity(), Pyramid(), decoder, hidden_dim=8, query_pool_size=360,
            query_evidence_dim=32, checkpoint_strips=False, first_sampling=True, first_weighting=True)
        with torch.no_grad():
            model.first_sampling_head.projection.weight.normal_(std=.01)
            model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in model.decoder.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
        images = torch.randn(1, 16, 160, 192)
        flags = [p.requires_grad for p in model.parameters()]
        training = [m.training for m in model.modules()]
        self.assertTrue(probe.check_initial_identity(model, images)['passed'])
        self.assertEqual(flags, [p.requires_grad for p in model.parameters()])
        self.assertEqual(training, [m.training for m in model.modules()])
        model.eval().requires_grad_(False)
        model.first_weight_head.projection.weight.normal_(std=.05)
        self.assertTrue(probe.check_trained_intervention(model, images)['passed'])
        loader = SimpleNamespace(input_size_hw=(160, 192), targets=[dict(image_id=torch.tensor([3]),
            boxes=torch.tensor([[50., 40., 65., 55.]]), labels=torch.tensor([1]), area=torch.tensor([225.]),
            orig_size=torch.tensor([192, 160]))])
        matcher = HungarianMatcher(dict(cost_class=2, cost_bbox=5, cost_giou=2), use_focal_loss=True)
        capture = evaluation.PointWeightCapture(loader, matcher)
        handles = [model.frontend.register_forward_hook(capture.frontend),
            model.decoder.query_pos_head.register_forward_hook(capture.qpos),
            model.register_forward_hook(capture.finish)]
        model.first_sampling_observer = capture.observe
        try:
            with torch.no_grad(), patch.object(matcher, 'forward', wraps=matcher.forward) as matching:
                model.first_weight_enabled = True
                model(images)
                capture.begin_disabled()
                model.first_weight_enabled = False
                model(images)
            result = capture.result()
            self.assertTrue(result['passed'], result)
            self.assertEqual(matching.call_count, 1)
            self.assertTrue(model.first_sampling_enabled)
            self.assertGreater(capture.reference[0]['delta_pixels'].abs().sum(), 0)
            record = result['records'][0]
            first = record['stages']['pre_boxes']
            for stage in evaluation.STAGES:
                self.assertEqual(record['stages'][stage]['query_indices'], first['query_indices'])
                self.assertEqual(record['stages'][stage]['gt_indices'], first['gt_indices'])
        finally:
            for handle in handles:
                handle.remove()


if __name__ == '__main__':
    unittest.main()
