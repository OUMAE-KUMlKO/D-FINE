"""Predicted coarse size gates content only; geometry uses one common assignment."""
import importlib
import unittest

import torch
from torch import nn


def runner():
    return importlib.import_module('tools.evaluate_query_content_conditioned_scale')


class ConditionedScaleTests(unittest.TestCase):
    def test_input_pixel_scale_non_square_and_strict_threshold(self):
        boxes = torch.tensor([[[.5, .5, .08, .08], [.5, .5, .04, .04]]])
        size, mask = runner().coarse_size_gate(boxes, (100, 400), 16)
        torch.testing.assert_close(size, torch.tensor([[16., 8.]]), rtol=0, atol=0)
        self.assertEqual(mask.tolist(), [[False, True]])

    def test_frontend_hook_changes_only_gated_content_and_restores_state(self):
        from tests.test_query_content_model import frontend_case
        _, frontend, forward, _ = frontend_case()
        with torch.no_grad():
            frontend.content_head[-1].weight.normal_(std=.1)
            frontend.content_head[-1].bias.fill_(.2)
            original = forward(frontend)
            state = {k: v.clone() for k, v in frontend.state_dict().items()}

        class Detector(nn.Module):
            def __init__(self):
                super().__init__()
                self.frontend = frontend
                self.last_output = None

            def forward(self, samples):
                self.last_output = forward(self.frontend)
                return dict(pred_boxes=self.last_output['boxes_unact'].sigmoid())

        detector = Detector()
        detector.frontend.content_enabled = False
        model = runner().ConditionedCaptureModel(detector)
        with torch.no_grad():
            model(torch.zeros(2, 3, 100, 400))
            torch.testing.assert_close(detector.last_output['content'], original['content'], rtol=0, atol=0)
            self.assertFalse(model.current_gate.any())
            model.threshold = 100.
            model(torch.zeros(2, 3, 100, 400))
            actual = detector.last_output
            gate = model.current_gate
            self.assertTrue(gate.any())
            self.assertTrue((~gate).any())
            base = original['pool']['memory'].gather(1, original['pool']['selected_local'][..., None].expand(-1, -1, 16)).detach()
            expected = torch.where(gate[..., None], base + 1.5 * original['pool']['content_delta'], original['content'])
            torch.testing.assert_close(actual['content'], expected, rtol=0, atol=0)
            for key in ('boxes_unact', 'enc_logits'):
                torch.testing.assert_close(actual[key], original[key], rtol=0, atol=0)
            for key in ('ids', 'selected_local'):
                torch.testing.assert_close(actual['pool'][key], original['pool'][key], rtol=0, atol=0)
        model.close()
        self.assertFalse(frontend.content_enabled)
        self.assertFalse(frontend._forward_hooks)
        for key, value in state.items():
            torch.testing.assert_close(frontend.state_dict()[key], value, rtol=0, atol=0)

    def test_geometry_matches_once_and_gate_counts_use_fixed_pairs(self):
        class Loader:
            sampler = None

            def __len__(self):
                return 1

            def __iter__(self):
                yield torch.zeros(1, 3, 10, 10), [dict(
                    image_id=torch.tensor([7]), boxes=torch.tensor([[2., 2., 4., 4.], [1., 1., 8., 8.]]),
                    labels=torch.tensor([0, 0]), area=torch.tensor([4., 2000.]), orig_size=torch.tensor([10, 10]))]

        class Model:
            threshold = None
            current_common = dict(pred_boxes=torch.tensor([[[.3, .3, .2, .2], [.5, .5, .7, .7], [.2, .2, .1, .1]]]),
                                  pred_logits=torch.ones(1, 3, 1))
            current_front = dict(selected_indices=torch.tensor([[5, 6, 7]]),
                                 boxes_unact=torch.zeros(1, 3, 4), enc_logits=torch.ones(1, 3, 1))
            current_boxes = current_common['pred_boxes']
            current_gate = torch.tensor([[False, False, False]])
            current_equivalent_side = torch.tensor([[2., 7., 1.]])

        calls = []

        def matcher(outputs, targets):
            calls.append(True)
            return dict(indices=[(torch.tensor([0, 1]), torch.tensor([0, 1]))])

        observer = runner().ConditionedGeometryLoader(Loader(), Model(), matcher, torch.device('cpu'))
        observer.begin(None)
        list(observer)
        self.assertTrue(observer.audit_result()['passed'])
        for threshold in (16., 24., 32.):
            observer.begin(threshold)
            observer.model.current_gate = torch.tensor([[True, False, True]])
            list(observer)
            self.assertTrue(observer.audit_result()['passed'])
            self.assertEqual(observer.matcher_calls, 0)
            stats = runner().summarize_gating(observer.records)
            self.assertEqual(stats['total_queries'], 3)
            self.assertEqual(stats['enhanced_queries'], 2)
            self.assertEqual(stats['enhanced_matched_queries'], 1)
            self.assertEqual(stats['enhanced_unmatched_queries'], 1)
            self.assertEqual(stats['matched_gt_groups']['small']['enhanced_matched_percent'], 100.)
            self.assertEqual(stats['matched_gt_groups']['small']['percent_of_enhanced_matches'], 100.)
            self.assertEqual(stats['matched_gt_groups']['medium']['enhanced_matched_percent'], 0.)
        self.assertEqual(len(calls), 1)
        observer.begin(16.)
        observer.model.current_front = {**observer.model.current_front, 'selected_indices': torch.tensor([[6, 5, 7]])}
        list(observer)
        self.assertFalse(observer.audit_result()['passed'])


if __name__ == '__main__':
    unittest.main()
