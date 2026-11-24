"""Ws-only ablation preserves the trained original content path and model state."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch

from tests.test_query_content_spatial import spatial_case
from tools import evaluate_query_content_ablation as evaluator


class SpatialAblationTests(unittest.TestCase):
    def case(self):
        frontend, run, _ = spatial_case('centered')
        with torch.no_grad():
            frontend.content_head.spatial_projection.weight.normal_(std=.15)
        return SimpleNamespace(frontend=frontend), run

    def test_spatial_off_removes_only_ws_and_preserves_all_state(self):
        model, run = self.case()
        original = run(model.frontend)
        state = {key: value.clone() for key, value in model.frontend.state_dict().items()}
        zero_ws = deepcopy(model.frontend)
        with torch.no_grad():
            zero_ws.content_head.spatial_projection.weight.zero_()
        expected = run(zero_ws)
        zero_ws.content_enabled = False
        no_content = run(zero_ws)
        with evaluator.disabled_branch(model, 'spatial') as intervention:
            self.assertTrue(model.frontend.content_enabled)
            actual = run(model.frontend)
            self.assertEqual(intervention['projection_calls'], 1)
            torch.testing.assert_close(actual['content'], expected['content'], rtol=0, atol=0)
            self.assertGreater(actual['pool']['content_delta'].abs().sum(), 0)
            self.assertFalse(torch.equal(actual['content'], no_content['content']))
            self.assertFalse(torch.equal(actual['content'], original['content']))
            for key in ('enc_logits', 'boxes_unact'):
                torch.testing.assert_close(actual[key], original[key], rtol=0, atol=0)
        for key, value in state.items():
            torch.testing.assert_close(model.frontend.state_dict()[key], value, rtol=0, atol=0)
        restored = run(model.frontend)
        torch.testing.assert_close(restored['content'], original['content'], rtol=0, atol=0)
        self.assertEqual(len(model.frontend.content_head.spatial_projection._forward_hooks), 0)

    def test_spatial_exception_removes_hook_without_changing_state(self):
        model, run = self.case()
        before = run(model.frontend)['content']
        state = {key: value.clone() for key, value in model.frontend.state_dict().items()}
        with self.assertRaisesRegex(RuntimeError, 'probe failure'):
            with evaluator.disabled_branch(model, 'spatial'):
                run(model.frontend)
                raise RuntimeError('probe failure')
        self.assertTrue(model.frontend.content_enabled)
        self.assertEqual(len(model.frontend.content_head.spatial_projection._forward_hooks), 0)
        for key, value in state.items():
            torch.testing.assert_close(model.frontend.state_dict()[key], value, rtol=0, atol=0)
        torch.testing.assert_close(run(model.frontend)['content'], before, rtol=0, atol=0)

    def test_spatial_rejects_wrong_mode_missing_projection_or_disabled_content(self):
        for failure in ('mean', 'none', 'missing_projection', 'disabled_content'):
            with self.subTest(failure=failure):
                model, _ = self.case()
                if failure in ('mean', 'none'):
                    model.frontend.content_spatial_mode = failure
                elif failure == 'missing_projection':
                    model.frontend.content_head.spatial_projection = None
                else:
                    model.frontend.content_enabled = False
                with self.assertRaises(ValueError):
                    with evaluator.disabled_branch(model, 'spatial'):
                        pass

    def test_original_content_switch_and_exception_restore_are_preserved(self):
        model, run = self.case()
        for originally_enabled in (True, False):
            model.frontend.content_enabled = originally_enabled
            with self.assertRaisesRegex(RuntimeError, 'probe failure'):
                with evaluator.disabled_branch(model, 'content') as intervention:
                    self.assertFalse(model.frontend.content_enabled)
                    result = run(model.frontend)
                    self.assertEqual(result['pool']['content_delta'].count_nonzero(), 0)
                    self.assertEqual(intervention['projection_calls'], 0)
                    raise RuntimeError('probe failure')
            self.assertEqual(model.frontend.content_enabled, originally_enabled)

    def test_rejects_unknown_target(self):
        model, _ = self.case()
        with self.assertRaises(ValueError):
            with evaluator.disabled_branch(model, 'unknown'):
                pass


if __name__ == '__main__':
    unittest.main()
