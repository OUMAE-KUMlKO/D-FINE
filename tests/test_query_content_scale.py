"""Residual scale changes content before addition and preserves fixed assignment."""
import importlib
import unittest

import torch
from torch import nn


def runner():
    return importlib.import_module('tools.evaluate_query_content_scale')


class ContentScaleTests(unittest.TestCase):
    def test_scale_one_returns_identical_tensor_and_zero_returns_exact_zero(self):
        scale = runner().ResidualScale()
        value = torch.tensor([1.234567, -3.1])
        scale.alpha = 1.
        self.assertIs(scale(None, (), value), value)
        for alpha in (0., .5, 1.5):
            scale.alpha = alpha
            expected = torch.zeros_like(value) if alpha == 0 else value * alpha
            torch.testing.assert_close(scale(None, (), value), expected, rtol=0, atol=0)

    def test_real_frontend_scale_keeps_score_selection_reference_and_state(self):
        from tests.test_query_content_model import frontend_case
        _, frontend, forward, _ = frontend_case()
        with torch.no_grad():
            frontend.content_head[-1].weight.normal_(std=.1)
            frontend.content_head[-1].bias.fill_(.2)
            state = {k: v.clone() for k, v in frontend.state_dict().items()}
            frontend.content_enabled = False
            disabled = forward(frontend)
            frontend.content_enabled = True
            original = forward(frontend)
            scale = runner().ResidualScale()
            handle = frontend.content_head.register_forward_hook(scale)
            try:
                for alpha in (0., 1., .5, 1.5):
                    scale.alpha = alpha
                    actual = forward(frontend)
                    expected = (original['content'] if alpha == 1 else disabled['content']
                                if alpha == 0 else disabled['content'] + alpha * original['pool']['content_delta'])
                    torch.testing.assert_close(actual['content'], expected, rtol=0, atol=0)
                    for key in ('boxes_unact', 'enc_logits'):
                        torch.testing.assert_close(actual[key], original[key], rtol=0, atol=0)
                    for key in ('ids', 'selected_local'):
                        torch.testing.assert_close(actual['pool'][key], original['pool'][key], rtol=0, atol=0)
            finally:
                handle.remove()
            for key, value in state.items():
                torch.testing.assert_close(frontend.state_dict()[key], value, rtol=0, atol=0)

    def test_model_restores_switch_removes_hooks_and_has_no_new_state_keys(self):
        from tests.test_query_content_model import frontend_case
        _, frontend, forward, _ = frontend_case()

        class Detector(nn.Module):
            def __init__(self):
                super().__init__()
                self.frontend = frontend

            def forward(self, samples):
                output = forward(self.frontend)
                return dict(pred_boxes=output['boxes_unact'].sigmoid())

        detector = Detector()
        detector.frontend.content_enabled = False
        old_keys = list(detector.state_dict())
        model = runner().ScaleCaptureModel(detector)
        model.scale.alpha = .5
        model(torch.zeros(1))
        self.assertEqual(list(detector.state_dict()), old_keys)
        self.assertEqual(model.current_front['selected_indices'].shape, (2, 300))
        model.close()
        self.assertFalse(detector.frontend.content_enabled)
        self.assertFalse(detector.frontend.content_head._forward_hooks)
        self.assertFalse(detector.frontend._forward_hooks)

    def test_geometry_loader_matches_once_then_reuses_indices_for_every_scale(self):
        class Loader:
            sampler = None

            def __len__(self):
                return 1

            def __iter__(self):
                yield torch.zeros(1, 3, 10, 10), [dict(
                    image_id=torch.tensor([7]), boxes=torch.tensor([[2., 2., 4., 4.]]),
                    labels=torch.tensor([0]), area=torch.tensor([4.]), orig_size=torch.tensor([10, 10]))]

        class Model:
            scale = type('Scale', (), {'alpha': 0.})()
            current_common = dict(pred_boxes=torch.tensor([[[.3, .3, .2, .2]]]),
                                  pred_logits=torch.tensor([[[1.]]]))
            current_front = dict(selected_indices=torch.tensor([[5]]),
                                 boxes_unact=torch.zeros(1, 1, 4), enc_logits=torch.ones(1, 1, 1))
            current_boxes = current_common['pred_boxes']

        calls = []

        def matcher(outputs, targets):
            calls.append(True)
            return dict(indices=[(torch.tensor([0]), torch.tensor([0]))])

        observer = runner().GeometryLoader(Loader(), Model(), matcher, torch.device('cpu'))
        for alpha in (0., 1., .5, 1.5):
            observer.begin(alpha)
            list(observer)
            self.assertEqual(observer.records[0]['query_indices'], [0])
            self.assertEqual(observer.records[0]['gt_indices'], [0])
            self.assertTrue(observer.audit_result()['passed'])
            self.assertEqual(observer.matcher_calls, int(alpha == 0))
        self.assertEqual(len(calls), 1)
        observer.begin(.5)
        observer.model.current_front = {**observer.model.current_front,
                                        'selected_indices': torch.tensor([[6]])}
        list(observer)
        self.assertFalse(observer.audit_result()['passed'])


if __name__ == '__main__':
    unittest.main()
