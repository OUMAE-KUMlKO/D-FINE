"""Minimal real-model and numerical checks for tangent geometry diagnostics."""
import math
from types import SimpleNamespace
import unittest

import torch

from tools.diagnose_tangent_sampling import (
    observe_model, paired_batch, tangent_statistics, summarize_matched_sampling,
)


class TangentDiagnosticTests(unittest.TestCase):
    def test_real_paired_capture_zero_then_nonzero_keeps_one_assignment(self):
        from tests.test_tangent_sampling import TangentSamplingTest
        from src.zoo.dfine.matcher import HungarianMatcher

        model = TangentSamplingTest().make_model().eval().requires_grad_(False)
        images = torch.randn(1, 16, 160, 192)
        targets = [dict(image_id=torch.tensor(7), labels=torch.tensor([0, 1]),
            boxes=torch.tensor([[40., 50., 55., 66.], [90., 100., 145., 150.]]),
            area=torch.tensor([240., 2750.]), orig_size=torch.tensor([192, 160]))]
        loader = SimpleNamespace(input_size_hw=(160,192))
        matcher = HungarianMatcher(weight_dict={'cost_class':2,'cost_bbox':5,'cost_giou':2})
        previous = model.first_sampling_observer
        with observe_model(model, loader, matcher) as capture:
            zero, checks = paired_batch(model, capture, images, targets)
            self.assertTrue(all(checks.values()))
            self.assertEqual(capture.matcher_calls, 1)
            for stage in ('pre_boxes','first_g5','final'):
                record = zero[0]['stages'][stage]
                self.assertEqual(record['off_iou'], record['on_iou'])
                self.assertEqual(record['query_indices'], zero[0]['stages']['final']['query_indices'])
            self.assertEqual(max(zero[0]['sampling']['displacement_max_abs_px']), 0)
            with torch.no_grad():
                model.first_sampling_head.tangent_projection.weight.normal_(std=.01)
            changed, checks = paired_batch(model, capture, images, targets)
            self.assertTrue(all(checks.values()))
            self.assertEqual(capture.matcher_calls, 2)
            self.assertGreater(max(changed[0]['sampling']['displacement_max_abs_px']),0)
            self.assertGreater(max(changed[0]['sampling']['new_logit_mean_abs']),0)
            grouped = summarize_matched_sampling(changed)
            self.assertEqual(grouped['groups']['small']['matched_gt'], 1)
            self.assertEqual(grouped['groups']['medium']['matched_gt'], 1)
        self.assertIs(model.first_sampling_observer, previous)
        self.assertTrue(model.first_sampling_head.tangent_enabled)

    def test_saturation_threshold_derivative_and_logits_use_actual_offsets(self):
        old = torch.tensor([[[0., math.atanh(.96), math.atanh(.995), -math.atanh(.995)]]],dtype=torch.float64)
        added = torch.tensor([[[.1,.1,.1,-.1]]],dtype=torch.float64)
        common = dict(old_logits=old, tangent_detail=torch.zeros(1,1,1))
        off = dict(common,delta_pixels=2*old.tanh())
        on = dict(common,new_logits=added,delta_pixels=2*(old+added).tanh())
        stats = tangent_statistics(on,off)
        self.assertEqual(stats['off_saturation_ge_0_95'].item(), .75)
        self.assertEqual(stats['off_saturation_ge_0_99'].item(), .5)
        self.assertAlmostEqual(stats['off_tanh_derivative_mean'].item(), float((1-old.tanh().square()).mean()))
        self.assertAlmostEqual(stats['new_logit_mean_abs'].item(), .1)
        bad = dict(off,old_logits=old+1)
        with self.assertRaisesRegex(ValueError,'original spatial projection'):
            tangent_statistics(on,bad)


if __name__ == '__main__':
    unittest.main()
