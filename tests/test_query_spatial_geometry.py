"""Geometry runner uses the Ws intervention while keeping the original content."""
from copy import deepcopy
import unittest

import torch
from torch import nn

from tests.test_query_content_spatial import spatial_case
from tools import diagnose_query_content_geometry as diagnostic


class SpatialGeometryTests(unittest.TestCase):
    def case(self):
        frontend, forward, _ = spatial_case('centered')
        with torch.no_grad():
            frontend.content_head.spatial_projection.weight.normal_(std=.1)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.frontend = frontend

            def forward(self, _samples):
                return forward(self.frontend)

        return Model(), forward

    def test_ws_pair_preserves_content_and_selection_and_measures_real_outputs(self):
        model, forward = self.case()
        expected_on = model(None)
        zero_ws = deepcopy(model.frontend)
        with torch.no_grad():
            zero_ws.content_head.spatial_projection.weight.zero_()
        expected_off = forward(zero_ws)
        on, off, common, audit, amplitude = diagnostic.run_pair(model, None, 'spatial')
        torch.testing.assert_close(on['content'], expected_on['content'], rtol=0, atol=0)
        torch.testing.assert_close(off['content'], expected_off['content'], rtol=0, atol=0)
        torch.testing.assert_close(common['pred_boxes'], on['boxes_unact'].sigmoid(), rtol=0, atol=0)
        self.assertTrue(audit['passed'])
        self.assertTrue(audit['original_content_preserved'])
        self.assertEqual(audit['ws_projection_calls'], 1)
        self.assertGreater(off['pool']['content_delta'].abs().sum(), 0)
        delta = (on['pool']['content_delta'].double() - off['pool']['content_delta'].double()).square().mean(-1).sqrt()
        torch.testing.assert_close(amplitude['content_delta_rms'], delta)
        torch.testing.assert_close(model(None)['content'], expected_on['content'], rtol=0, atol=0)
        self.assertTrue(model.frontend.content_enabled)

    def test_original_whole_content_pair_is_preserved(self):
        model, _ = self.case()
        on, off, _, audit, amplitude = diagnostic.run_pair(model, None, 'content')
        self.assertTrue(audit['passed'])
        self.assertIsNone(amplitude)
        self.assertGreater(on['pool']['content_delta'].abs().sum(), 0)
        self.assertEqual(off['pool']['content_delta'].count_nonzero(), 0)
        self.assertTrue(model.frontend.content_enabled)

    def test_decomposed_pair_keeps_predictions_and_adds_stage_measurements(self):
        model, _ = self.case()
        on, off, _, audit, old = diagnostic.run_pair(model, None, 'spatial')
        new_on, new_off, _, new_audit, values = diagnostic.run_pair(
            model, None, 'spatial', decompose=True)
        torch.testing.assert_close(new_on['content'], on['content'], rtol=0, atol=0)
        torch.testing.assert_close(new_off['content'], off['content'], rtol=0, atol=0)
        self.assertTrue(audit['passed'] and new_audit['passed'])
        for key, value in old.items():
            torch.testing.assert_close(values[key], value, rtol=0, atol=0)
        for key in ('gate_mean', 'gated_delta_rms', 'gate_delta_gain',
                    'output_delta_gain', 'projection_roundoff_rms'):
            self.assertIn(key, values)
            self.assertEqual(values[key].shape, old['query_rms'].shape)
        self.assertTrue(model.frontend.content_enabled)


if __name__ == '__main__':
    unittest.main()
