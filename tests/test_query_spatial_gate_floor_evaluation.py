"""Three-arm inference preserves the baseline and the common coarse assignment."""
import importlib
import unittest

import torch
from torch import nn

from tests.test_query_content_spatial import spatial_case


class GateFloorEvaluationTests(unittest.TestCase):
    def test_triplet_preserves_original_and_off_and_audits_fixed_selection(self):
        frontend, forward, _ = spatial_case('centered')
        with torch.no_grad():
            frontend.content_head.spatial_projection.weight.normal_(std=.1)
            frontend.content_head.query_gate.weight.zero_()
            frontend.content_head.query_gate.bias.fill_(-9.)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.frontend = frontend

            def forward(self, _samples):
                value = forward(self.frontend)
                return dict(pred_boxes=value['boxes_unact'].sigmoid(),
                            pred_logits=value['content'])

        model = Model().eval()
        reference = model(None)
        runner = importlib.import_module('tools.evaluate_query_spatial_gate_floor')
        outputs, common, audit = runner.run_triplet(model, None, .01, check_identities=True)
        self.assertEqual(set(outputs), {'original', 'floor', 'off'})
        self.assertTrue(audit['passed'])
        self.assertTrue(audit['zero_floor_matches_original'])
        self.assertTrue(audit['floor_off_matches_unmodified_off'])
        self.assertEqual(audit['floor_on']['calls'], 1)
        self.assertEqual(audit['floor_off']['nonzero_correction_calls'], 0)
        self.assertEqual(audit['ws_off_calls'], 1)
        self.assertFalse(torch.equal(outputs['floor']['pred_logits'], reference['pred_logits']))
        torch.testing.assert_close(outputs['original']['pred_logits'], reference['pred_logits'], rtol=0, atol=0)
        torch.testing.assert_close(common['pred_boxes'], reference['pred_boxes'], rtol=0, atol=0)
        torch.testing.assert_close(model(None)['pred_logits'], reference['pred_logits'], rtol=0, atol=0)

    def test_metric_delta_uses_percentage_points_and_all_twelve_values(self):
        runner = importlib.import_module('tools.evaluate_query_spatial_gate_floor')
        a = {'coco_eval_bbox': [.2] * 12}
        b = {'coco_eval_bbox': [.201] * 12}
        result = runner.metric_delta(b, a)
        self.assertAlmostEqual(result['AP'], .1)
        self.assertAlmostEqual(result['APs'], .1)
        self.assertEqual(len(result['all_12']), 12)


if __name__ == '__main__':
    unittest.main()
