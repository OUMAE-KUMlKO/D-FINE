"""CPU checks for fixed-weight sampling intervention and fixed stage assignment."""
from copy import deepcopy
import importlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn


def runner():
    return importlib.import_module('tools.evaluate_boundary_first_sampling')


def snapshot():
    locations = torch.full((1, 2, 8, 12, 2), .25)
    return dict(content=torch.ones(1, 2, 4), boxes_unact=torch.ones(1, 2, 4),
                selected_indices=torch.tensor([[0, 1]]), evidence=torch.ones(1, 2, 4, 3, 32),
                qpos=torch.ones(1, 2, 4), delta_pixels=torch.zeros(1, 2, 8, 3, 2),
                original_locations=locations.clone(), locations=locations.clone(),
                attention_weights=torch.full((1, 2, 8, 12), 1/12),
                output=torch.ones(1, 2, 4))


class FirstSamplingEvaluationTests(unittest.TestCase):
    def test_raw_component_is_strict_and_has_no_ema_reproduction_target(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'last.pth'
            model = nn.Linear(2, 2, bias=False)
            torch.save(dict(model={'weight': torch.ones(2, 2)},
                            ema={'module': {'weight': torch.zeros(2, 2)}}, epoch=0,
                            metrics={'coco_eval_bbox': [.2]*12}), path)
            info = runner().load_component(model, path, 'model')
            self.assertTrue(torch.equal(model.weight, torch.ones(2, 2)))
            self.assertIsNone(info['expected_metrics'])
            self.assertFalse(info['reproduction_required'])
            info = runner().load_component(model, path, 'ema')
            self.assertTrue(torch.equal(model.weight, torch.zeros(2, 2)))
            self.assertTrue(info['reproduction_required'])
            self.assertEqual(info['expected_metrics']['coco_eval_bbox'], [.2]*12)
            torch.save(dict(model={}), path)
            with self.assertRaises(RuntimeError):
                runner().load_component(model, path, 'model')

    def test_actual_normalized_displacement_is_converted_to_input_pixels(self):
        off, on = snapshot(), snapshot()
        on['delta_pixels'][..., 0] = 1.
        on['delta_pixels'][..., 1] = -.5
        on['locations'][..., :3, :] += torch.tensor([1/640, -.5/320])
        on['output'] *= 1.02
        checks, values = runner().compare_sampling(on, off, (320, 640))
        self.assertTrue(all(checks.values()), checks)
        self.assertTrue(torch.allclose(values['displacement_l2_px'], torch.full((1, 2), 1.25**.5, dtype=torch.float64), atol=1e-4))
        self.assertTrue(torch.allclose(values['cross_attention_relative_l2'], torch.full((1, 2), .02, dtype=torch.float64), atol=1e-6))

    def test_changes_outside_sampling_offset_fail_invariants(self):
        for field in ('content', 'boxes_unact', 'selected_indices', 'qpos', 'attention_weights',
                      'original_locations', 'evidence'):
            off, on = snapshot(), snapshot()
            on[field].flatten()[0] += 1
            checks, _ = runner().compare_sampling(on, off, (640, 640))
            self.assertFalse(all(checks.values()), field)
        off, on = snapshot(), snapshot()
        on['locations'][..., 3, 0] += .001
        checks, _ = runner().compare_sampling(on, off, (640, 640))
        self.assertFalse(checks['other_levels_locations_equal'])
        off['delta_pixels'][..., 0] = .01
        checks, _ = runner().compare_sampling(on, off, (640, 640))
        self.assertFalse(checks['off_delta_zero'])

    def test_stage_geometry_uses_supplied_indices_for_every_stage(self):
        # Deliberately bind GT 0 to query 1: improving query 0 must not rematch it.
        target = dict(image_id=torch.tensor([7]), boxes=torch.tensor([[40., 40., 60., 60.]]),
                      labels=torch.tensor([0]), area=torch.tensor([400.]), orig_size=torch.tensor([100, 100]))
        coarse = torch.tensor([[[.5, .5, .2, .2], [.7, .5, .2, .2]]])
        stages_off = {key: coarse.clone() for key in runner().STAGES}
        stages_on = deepcopy(stages_off)
        stages_on['pre_boxes'][0, 1, 0] = .6
        stages_on['first_g5'][0, 1, 0] = .55
        stages_on['final'][0, 1, 0] = .5
        records = runner().stage_geometry_records(
            [target], (100, 100), coarse, stages_off, stages_on,
            [(torch.tensor([1]), torch.tensor([0]))])
        stages = records[0]['stages']
        self.assertTrue(all(stage['query_indices'] == [1] for stage in stages.values()))
        self.assertLess(stages['pre_boxes']['on_iou'][0], stages['first_g5']['on_iou'][0])
        self.assertLess(stages['first_g5']['on_iou'][0], stages['final']['on_iou'][0])

    def test_real_model_observer_matches_once_and_captures_all_stages(self):
        from tests.test_boundary_first_sampling import BoundaryFirstSamplingTest
        from src.zoo.dfine.matcher import HungarianMatcher

        model = BoundaryFirstSamplingTest().make_model().eval()
        with torch.no_grad():
            model.first_sampling_head.projection.weight.normal_(std=.01)
        loader = SimpleNamespace(input_size_hw=(160, 192), targets=[dict(
            image_id=torch.tensor([3]), boxes=torch.tensor([[50., 40., 65., 55.]]),
            labels=torch.tensor([1]), area=torch.tensor([225.]), orig_size=torch.tensor([192, 160]))])
        matcher = HungarianMatcher(dict(cost_class=2, cost_bbox=5, cost_giou=2), use_focal_loss=True)
        capture = runner().SamplingCapture(loader, matcher)
        handles = [model.frontend.register_forward_hook(capture.frontend),
                   model.decoder.query_pos_head.register_forward_hook(capture.qpos),
                   model.register_forward_hook(capture.finish)]
        model.first_sampling_observer = capture.observe
        try:
            images = torch.randn(1, 16, 160, 192)
            with torch.no_grad(), patch.object(matcher, 'forward', wraps=matcher.forward) as matching:
                model(images)
                capture.begin_disabled()
                model.first_sampling_enabled = False
                model(images)
            self.assertEqual(matching.call_count, 1)
            result = capture.result()
            self.assertTrue(result['passed'], result)
            self.assertEqual(len(result['records']), 1)
            stages = result['records'][0]['stages']
            self.assertEqual(set(stages), set(runner().STAGES))
            self.assertTrue(all(stage['query_indices'] == stages['final']['query_indices'] for stage in stages.values()))
            summary = runner().summarize_sampling(result['records'])
            self.assertEqual(summary['groups']['overall']['queries'], 300)
            self.assertGreater(summary['groups']['overall']['displacement_l2_px']['mean'], 0.)
            self.assertGreater(summary['groups']['overall']['cross_attention_relative_l2']['mean'], 0.)
        finally:
            for handle in handles:
                handle.remove()


if __name__ == '__main__':
    unittest.main()
