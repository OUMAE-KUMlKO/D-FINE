"""CPU checks for gate-only OFF, fixed pairs, component metrics, and real hooks."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from tests.test_evaluate_boundary_first_sampling import snapshot
from tools import evaluate_query_condition_sampling as evaluation
from tools import probe_query_condition_sampling as probe


class QueryConditionDiagnosticsTests(unittest.TestCase):
    def test_off_keeps_original_offsets_and_compares_difference(self):
        normal, off = snapshot(), snapshot()
        for current, dx in ((normal, 1.5), (off, .75)):
            current['enc_logits'] = torch.ones(1, 2, 4)
            current['delta_pixels'][..., 0] = dx
            current['locations'][..., :3, 0] += dx / 640
        checks, values = evaluation.compare_conditions(normal, off, (320, 640))
        self.assertTrue(all(checks.values()), checks)
        self.assertNotIn('off_delta_zero', checks)
        self.assertTrue(torch.allclose(values['displacement_l2_px'], torch.full((1, 2), .75, dtype=torch.float64), atol=1e-4))
        off['locations'][..., 3, 0] += .01
        checks, _ = evaluation.compare_conditions(normal, off, (320, 640))
        self.assertFalse(checks['comparison_other_levels_original'])

    def test_new_off_target_is_source_enabled_not_disabled(self):
        reference = dict(passed=True, checkpoint_load=dict(epoch=83, component='ema.module'),
                         enabled_matches_checkpoint=True,
                         enabled_metrics={'coco_eval_bbox': [.3] * 12},
                         disabled_metrics={'coco_eval_bbox': [.2] * 12})
        self.assertEqual(evaluation.reference_enabled_metrics(reference), reference['enabled_metrics'])
        reference['sampling_scale'] = 2.
        with self.assertRaises(ValueError):
            evaluation.reference_enabled_metrics(reference)

    def test_component_loading_is_strict_and_uses_its_saved_metrics(self):
        model = nn.Linear(1, 1, bias=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'last.pth'
            torch.save(dict(model={'weight': torch.ones(1, 1)}, ema={'module': {'weight': torch.zeros(1, 1)}},
                            raw_metrics={'coco_eval_bbox': [.2] * 12}, metrics={'coco_eval_bbox': [.3] * 12}, epoch=97), path)
            raw = evaluation.load_component(model, path, 'model')
            self.assertEqual(raw['expected_metrics']['coco_eval_bbox'], [.2] * 12)
            self.assertEqual(model.weight.item(), 1.)
            ema = evaluation.load_component(model, path, 'ema')
            self.assertEqual(ema['expected_metrics']['coco_eval_bbox'], [.3] * 12)
            self.assertEqual(model.weight.item(), 0.)
            torch.save(dict(model={}, raw_metrics={'coco_eval_bbox': [.2] * 12}), path)
            with self.assertRaises(RuntimeError):
                evaluation.load_component(model, path, 'model')

    def test_all_three_stages_use_supplied_query_gt_pair(self):
        target = dict(image_id=torch.tensor([7]), boxes=torch.tensor([[40., 40., 60., 60.]]),
                      labels=torch.tensor([0]), area=torch.tensor([400.]), orig_size=torch.tensor([100, 100]))
        coarse = torch.tensor([[[.5, .5, .2, .2], [.7, .5, .2, .2]]])
        other = {stage: coarse.clone() for stage in evaluation.STAGES}
        normal = deepcopy(other)
        normal['pre_boxes'][0, 1, 0] = .6
        normal['first_g5'][0, 1, 0] = .55
        normal['final'][0, 1, 0] = .5
        record = evaluation.stage_geometry_records([target], (100, 100), coarse, other, normal,
                                                   [(torch.tensor([1]), torch.tensor([0]))])[0]
        self.assertTrue(all(stage['query_indices'] == [1] and stage['gt_indices'] == [0] for stage in record['stages'].values()))
        self.assertLess(record['stages']['pre_boxes']['on_iou'][0], record['stages']['final']['on_iou'][0])

    def test_detached_encoder_query_and_no_self_shuffle_are_required(self):
        source = torch.randn(2, 3, 16)
        permutation = torch.tensor([1, 2, 0])
        payload = dict(mode='shuffle', original_query=source, condition_query=source[:, permutation],
                       gate=torch.ones(2, 3, 32), permutation=permutation)
        self.assertTrue(probe.audit_condition(payload, source)['shuffle_no_self_pairs'])
        payload['permutation'] = torch.arange(3)
        with self.assertRaises(AssertionError):
            probe.audit_condition(payload, source)
        payload.update(mode='normal', original_query=source.requires_grad_(), condition_query=source)
        with self.assertRaises(AssertionError):
            probe.audit_condition(payload, source)

    def test_localization_gradients_exist_at_all_three_stages(self):
        weight = torch.ones(2, requires_grad=True)
        losses = {key: weight.square().sum() for key in (
            'loss_bbox_pre', 'loss_giou_pre', 'loss_bbox_aux_0', 'loss_giou_aux_0', 'loss_bbox', 'loss_giou')}
        class Scaler:
            def scale(self, value): return value * 128
            def get_scale(self): return 128
        report = probe.localization_gradient_report(losses, weight, Scaler())
        self.assertTrue(all(item['norm'] > 0 for item in report.values()))
        losses['loss_bbox'] = losses['loss_giou'] = weight.sum() * 0
        with self.assertRaises(AssertionError):
            probe.localization_gradient_report(losses, weight, Scaler())

    def test_gate_distribution_aggregates_without_weighting_images_equally(self):
        result = evaluation.summarize_gates([evaluation.gate_statistics(torch.tensor([.5, 1.5])),
                                             evaluation.gate_statistics(torch.ones(4))])
        self.assertEqual(result['count'], 6)
        self.assertEqual(result['mean'], 1.)
        self.assertEqual(sum(result['histogram_counts']), 6)
        self.assertAlmostEqual(result['nonunit_fraction'], 1 / 3)

    def test_real_model_identity_three_pass_capture_and_single_match(self):
        from tests.test_boundary_first_sampling import Pyramid
        from src.zoo.dfine.boundary_score import DFINEBoundaryScore
        from src.zoo.dfine.dfine_decoder import DFINETransformer
        from src.zoo.dfine.matcher import HungarianMatcher

        torch.manual_seed(32)
        decoder = DFINETransformer(num_classes=4, hidden_dim=16, num_queries=300, feat_channels=[16] * 3,
            feat_strides=[8, 16, 32], num_levels=3, num_layers=6, nhead=8, num_points=[3, 6, 3],
            dim_feedforward=32, num_denoising=4)
        model = DFINEBoundaryScore(nn.Identity(), Pyramid(), decoder, hidden_dim=8, query_pool_size=360,
            query_evidence_dim=32, checkpoint_strips=False, first_sampling=True, first_sampling_query_conditioned=True)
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
        model.first_sampling_head.query_projection.weight.normal_(std=.05)
        loader = SimpleNamespace(input_size_hw=(160, 192), targets=[dict(image_id=torch.tensor([3]),
            boxes=torch.tensor([[50., 40., 65., 55.]]), labels=torch.tensor([1]), area=torch.tensor([225.]),
            orig_size=torch.tensor([192, 160]))])
        matcher = HungarianMatcher(dict(cost_class=2, cost_bbox=5, cost_giou=2), use_focal_loss=True)
        capture = evaluation.ConditionSamplingCapture(loader, matcher)
        handles = [model.frontend.register_forward_hook(capture.frontend),
                   model.decoder.query_pos_head.register_forward_hook(capture.qpos),
                   model.register_forward_hook(capture.finish)]
        model.first_sampling_observer = capture.observe
        model.first_sampling_head.condition_observer = capture.observe_condition
        try:
            with torch.no_grad(), patch.object(matcher, 'forward', wraps=matcher.forward) as matching:
                for mode in probe.MODES:
                    if mode != 'normal':
                        capture.begin_condition(mode)
                    model.first_sampling_head.condition_mode = mode
                    model(images)
                    self.assertTrue(model.first_sampling_enabled)
            result = capture.result()
            self.assertTrue(result['passed'], result)
            self.assertEqual(matching.call_count, 1)
            self.assertGreater(capture.reference[0]['delta_pixels'].abs().sum(), 0)
            off, shuffle = (result['records'][mode][0] for mode in ('off', 'shuffle'))
            self.assertEqual(off['gate']['minimum'], 1.)
            self.assertEqual(off['gate']['maximum'], 1.)
            self.assertGreater(shuffle['gate']['nonunit_count'], 0)
            for stage in evaluation.STAGES:
                self.assertEqual(off['stages'][stage]['query_indices'], shuffle['stages'][stage]['query_indices'])
                self.assertEqual(off['stages'][stage]['gt_indices'], shuffle['stages'][stage]['gt_indices'])
        finally:
            for handle in handles:
                handle.remove()


if __name__ == '__main__':
    unittest.main()
