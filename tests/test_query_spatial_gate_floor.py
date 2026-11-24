"""Inference gate floors affect only the incremental Ws contribution."""
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import QueryConditionedContentHead
from tests.test_query_content_spatial import spatial_case
from tools.evaluate_query_content_ablation import disabled_branch
from tools.query_spatial_gate_floor import spatial_gate_floor


def head_case():
    torch.manual_seed(123)
    head = QueryConditionedContentHead(4, 4, 3).eval()
    with torch.no_grad():
        head.input_projection.bias.fill_(1.5)
        head.spatial_projection.weight.normal_(std=.4)
        head.output_projection.weight.normal_(std=.25)
        head.output_projection.bias.fill_(.7)
        gate = torch.tensor([.001, .005, .02, .5] * 8)
        head.query_gate.bias.copy_(torch.logit(gate / 2))
        head.query_gate.weight.normal_(std=.1)
    inputs = (torch.randn(2, 3, 4), torch.randn(2, 3, 4), torch.randn(2, 3, 3))
    model = SimpleNamespace(frontend=SimpleNamespace(
        content_head=head, content_enabled=True, content_spatial_mode='centered'))
    return head, model, inputs


class SpatialGateFloorTests(unittest.TestCase):
    def assert_no_hooks(self, head):
        for module in head.modules():
            self.assertEqual(len(module._forward_hooks), 0)
            self.assertEqual(len(module._forward_pre_hooks), 0)

    @torch.no_grad()
    def test_zero_floor_is_bitwise_identity(self):
        head, model, inputs = head_case()
        expected = head(*inputs)
        with spatial_gate_floor(model, 0.) as audit:
            actual = head(*inputs)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(audit['calls'], 1)
        self.assertEqual(audit['nonzero_correction_calls'], 0)
        self.assertEqual(audit['max_correction_abs'], 0.)
        self.assert_no_hooks(head)

    @torch.no_grad()
    def test_formula_preserves_original_gate_and_adds_no_projection_bias(self):
        for approximate in ('none', 'tanh'):
            with self.subTest(approximate=approximate):
                head, model, inputs = head_case()
                head.activation.approximate = approximate
                original = head(*inputs)
                base = head.input_projection(head.evidence_norm(inputs[0]))
                spatial = head.spatial_projection(F.layer_norm(inputs[2], (3,)))
                gate = 2 * head.query_gate(head.query_norm(inputs[1])).sigmoid()
                self.assertTrue((gate < .01).any())
                self.assertTrue((gate > .01).any())
                activation_on = F.gelu(base + spatial, approximate=approximate)
                activation_off = F.gelu(base, approximate=approximate)
                correction = F.linear((gate.clamp_min(.01) - gate)
                                      * (activation_on - activation_off),
                                      head.output_projection.weight, bias=None)
                expected = original + correction
                whole_head_clamp = head.output_projection(activation_on * gate.clamp_min(.01))
                with spatial_gate_floor(model, .01) as audit:
                    actual = head(*inputs)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertFalse(torch.allclose(actual, whole_head_clamp))
                self.assertFalse(torch.allclose(actual, expected + head.output_projection.bias))
                self.assertEqual(audit['calls'], 1)
                self.assertEqual(audit['nonzero_correction_calls'], 1)
                self.assertEqual(audit['max_correction_abs'], correction.abs().max().item())
                self.assert_no_hooks(head)

    @torch.no_grad()
    def test_floor_above_no_gate_is_bitwise_identity(self):
        head, model, inputs = head_case()
        head.query_gate.weight.zero_()
        head.query_gate.bias.zero_()
        expected = head(*inputs)
        with spatial_gate_floor(model, .01) as audit:
            actual = head(*inputs)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(audit['nonzero_correction_calls'], 0)
        self.assertEqual(audit['max_correction_abs'], 0.)

    @torch.no_grad()
    def test_spatial_off_is_identity_in_both_context_orders(self):
        for floor_first in (False, True):
            with self.subTest(floor_first=floor_first):
                head, model, inputs = head_case()
                with disabled_branch(model, 'spatial'):
                    expected = head(*inputs)
                with ExitStack() as stack:
                    if floor_first:
                        audit = stack.enter_context(spatial_gate_floor(model, .01))
                        stack.enter_context(disabled_branch(model, 'spatial'))
                    else:
                        stack.enter_context(disabled_branch(model, 'spatial'))
                        audit = stack.enter_context(spatial_gate_floor(model, .01))
                    actual = head(*inputs)
                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(audit['calls'], 1)
                self.assertEqual(audit['nonzero_correction_calls'], 0)
                self.assertEqual(audit['max_correction_abs'], 0.)
                self.assert_no_hooks(head)

    @torch.no_grad()
    def test_frontend_changes_content_only_without_extra_sampling_or_state_changes(self):
        frontend, run, _ = spatial_case('centered')
        frontend.eval()
        model = SimpleNamespace(frontend=frontend)
        head = frontend.content_head
        head.spatial_projection.weight.normal_(std=.2)
        head.query_gate.bias.fill_(torch.logit(torch.tensor(.001 / 2)).item())
        original = run(frontend)
        state = {key: value.clone() for key, value in frontend.state_dict().items()}
        forward = head.forward.__func__
        with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sample:
            with spatial_gate_floor(model, .01) as audit:
                actual = run(frontend)
        self.assertEqual(sample.call_count, 1)
        self.assertFalse(torch.equal(actual['content'], original['content']))
        for key in ('boxes_unact', 'enc_logits', 'enc_boxes'):
            self.assertTrue(torch.equal(actual[key], original[key]), key)
        for key in original['pool']:
            if key != 'content_delta':
                self.assertTrue(torch.equal(actual['pool'][key], original['pool'][key]), key)
        self.assertEqual(audit['calls'], 1)
        self.assertEqual(audit['nonzero_correction_calls'], 1)
        self.assertIs(head.forward.__func__, forward)
        self.assertTrue(frontend.content_enabled)
        for key, value in state.items():
            self.assertTrue(torch.equal(frontend.state_dict()[key], value), key)
        self.assert_no_hooks(head)
        self.assertTrue(torch.equal(run(frontend)['content'], original['content']))

    @torch.no_grad()
    def test_cleanup_after_body_and_forward_exceptions(self):
        for inside_forward in (False, True):
            with self.subTest(inside_forward=inside_forward):
                head, model, inputs = head_case()
                expected = head(*inputs)
                with self.assertRaisesRegex(RuntimeError, 'probe failure'):
                    with spatial_gate_floor(model, .01):
                        if inside_forward:
                            def fail(_module, _inputs, _output):
                                raise RuntimeError('probe failure')
                            handle = head.output_projection.register_forward_hook(fail)
                            try:
                                head(*inputs)
                            finally:
                                handle.remove()
                        else:
                            head(*inputs)
                            raise RuntimeError('probe failure')
                self.assert_no_hooks(head)
                self.assertTrue(torch.equal(head(*inputs), expected))

    def test_registration_failure_removes_preceding_hooks(self):
        head, model, _ = head_case()
        with patch.object(head.query_gate, 'register_forward_hook',
                          side_effect=RuntimeError('registration failure')):
            with self.assertRaisesRegex(RuntimeError, 'registration failure'):
                with spatial_gate_floor(model, .01):
                    pass
        self.assert_no_hooks(head)

    def test_rejects_invalid_floor_and_unsupported_head(self):
        for tau in (-.01, 2.01, float('nan'), float('inf')):
            with self.subTest(tau=tau):
                head, model, _ = head_case()
                with self.assertRaises(ValueError):
                    with spatial_gate_floor(model, tau):
                        pass
                self.assert_no_hooks(head)
        for failure in ('mean', 'none', 'disabled', 'missing_spatial', 'unconditioned'):
            with self.subTest(failure=failure):
                head, model, _ = head_case()
                if failure in ('mean', 'none'):
                    model.frontend.content_spatial_mode = failure
                elif failure == 'disabled':
                    model.frontend.content_enabled = False
                elif failure == 'missing_spatial':
                    head.spatial_projection = None
                else:
                    model.frontend.content_head = torch.nn.Linear(4, 4)
                with self.assertRaises(ValueError):
                    with spatial_gate_floor(model, .01):
                        pass
                self.assert_no_hooks(head)


if __name__ == '__main__':
    unittest.main()
