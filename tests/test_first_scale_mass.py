"""Small CPU checks for fixed first-scale logit interventions."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tools import evaluate_first_scale_mass as evaluation


class FirstScaleMassTests(unittest.TestCase):
    def test_hook_shape_guard_and_zero_identity(self):
        from src.zoo.dfine.dfine_decoder import MSDeformableAttention
        attention = MSDeformableAttention(16, 8, 3, [3, 6, 3])
        shift = evaluation.FirstScaleMassShift(attention)
        value = torch.randn(1, 2, 96)
        self.assertIs(shift(None, (), value), value)
        shift.gamma = .25
        changed = shift(None, (), value).reshape(1, 2, 8, 12)
        self.assertTrue(torch.equal(changed[..., 3:], value.reshape(1, 2, 8, 12)[..., 3:]))
        torch.testing.assert_close(changed[..., :3], value.reshape(1, 2, 8, 12)[..., :3] + .25)
        with self.assertRaises(ValueError):
            shift(None, (), torch.zeros(1, 2, 95))
        with self.assertRaises(ValueError):
            evaluation.FirstScaleMassShift(MSDeformableAttention(16, 8, 3, [4, 4, 4]))

    def test_real_model_three_modes_keep_locations_and_single_assignment(self):
        from tests.test_boundary_point_weight import BoundaryPointWeightTest
        from src.zoo.dfine.matcher import HungarianMatcher

        model = BoundaryPointWeightTest().make_model(weighting=False).eval().requires_grad_(False)
        loader = SimpleNamespace(input_size_hw=(160, 192), targets=[dict(image_id=torch.tensor([3]),
            boxes=torch.tensor([[50., 40., 65., 55.]]), labels=torch.tensor([1]), area=torch.tensor([225.]),
            orig_size=torch.tensor([192, 160]))])
        matcher = HungarianMatcher(dict(cost_class=2, cost_bbox=5, cost_giou=2), use_focal_loss=True)
        capture = evaluation.ScaleMassCapture(loader, matcher)
        attention = model.decoder.decoder.layers[0].cross_attn
        shift = evaluation.FirstScaleMassShift(attention, capture.logits)
        handles = [model.frontend.register_forward_hook(capture.frontend),
            model.decoder.query_pos_head.register_forward_hook(capture.qpos),
            model.register_forward_hook(capture.finish), attention.attention_weights.register_forward_hook(shift)]
        model.first_sampling_observer = capture.observe
        images = torch.randn(1, 16, 160, 192)
        try:
            with torch.no_grad(), patch.object(matcher, 'forward', wraps=matcher.forward) as matching:
                for mode, gamma in evaluation.MODES:
                    if gamma:
                        capture.begin_gamma(mode, gamma)
                    shift.gamma = gamma
                    model(images)
            result = capture.result()
            self.assertTrue(result['passed'], result)
            self.assertEqual(matching.call_count, 1)
            self.assertGreater(capture.reference[0]['delta_pixels'].abs().sum(), 0)
            positive = result['records']['positive'][0]
            negative = result['records']['negative'][0]
            self.assertTrue(all(value > 0 for value in positive['sampling']['stride8_mass_change']))
            self.assertTrue(all(value < 0 for value in negative['sampling']['stride8_mass_change']))
            for stage in evaluation.STAGES:
                self.assertEqual(positive['stages'][stage]['query_indices'], negative['stages'][stage]['query_indices'])
                self.assertEqual(positive['stages'][stage]['gt_indices'], negative['stages'][stage]['gt_indices'])
        finally:
            for handle in handles:
                handle.remove()

    def test_reference_requires_epoch83_ema_and_original_enabled_metrics(self):
        reference = dict(passed=True, checkpoint_load=dict(epoch=83, component='ema.module'),
            enabled_matches_checkpoint=True, enabled_metrics={'coco_eval_bbox': [.3] * 12},
            disabled_metrics={'coco_eval_bbox': [.2] * 12})
        loaded = dict(epoch=83, component='ema.module', expected_metrics=reference['enabled_metrics'])
        self.assertEqual(evaluation.validate_source_reference(loaded, reference), reference['enabled_metrics'])
        for wrong in (dict(loaded, epoch=87), dict(loaded, component='model'),
                      dict(loaded, expected_metrics=reference['disabled_metrics'])):
            with self.assertRaises(ValueError):
                evaluation.validate_source_reference(wrong, reference)

    def test_metric_delta_is_intervention_minus_baseline(self):
        base = {'coco_eval_bbox': [.3] * 12}
        changed = {'coco_eval_bbox': [.301] * 12}
        difference = evaluation.metric_difference(changed, base)
        self.assertAlmostEqual(difference['AP75'], .1)
        self.assertAlmostEqual(difference['APs'], .1)


if __name__ == '__main__':
    unittest.main()
