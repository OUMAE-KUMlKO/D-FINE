"""Read-only Ws amplitude measurements on the actual conditioned content head."""
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import QueryConditionedContentHead
from tools.evaluate_query_content_ablation import disabled_branch
from tools.query_spatial_amplitude import SpatialAmplitudeCapture, summarize_amplitude


METRICS = (
    'base_projection_rms', 'ws_projection_rms', 'ws_to_base_ratio',
    'activation_on_rms', 'activation_delta_rms', 'activation_delta_ratio',
    'content_on_rms', 'content_off_rms', 'content_delta_rms',
    'content_delta_to_on_ratio', 'query_rms', 'content_delta_to_query_ratio',
)


def head_case(zero_ws=False, hidden_dim=2):
    head = QueryConditionedContentHead(4, hidden_dim, 2).eval()
    with torch.no_grad():
        head.input_projection.weight.zero_()
        head.input_projection.bias.fill_(2.)
        head.spatial_projection.weight.zero_()
        if not zero_ws:
            head.spatial_projection.weight[:, 0] = .5
        head.output_projection.weight.fill_(.125)
        head.output_projection.bias.fill_(.1)
    inputs = (torch.ones(2, 3, 4), torch.arange(3., hidden_dim + 3.).expand(2, 3, hidden_dim),
              torch.tensor([1., -1.]).expand(2, 3, 2))
    model = SimpleNamespace(frontend=SimpleNamespace(
        content_head=head, content_enabled=True, content_spatial_mode='centered'))
    return head, model, inputs


class SpatialAmplitudeTests(unittest.TestCase):
    def capture_pair(self, head, model, inputs, decompose=False):
        with SpatialAmplitudeCapture(head, decompose=decompose) as capture:
            on = head(*inputs)
            capture.begin_off()
            with disabled_branch(model, 'spatial'):
                off = head(*inputs)
            values = capture.result()
        return on, off, values

    def assert_no_hooks(self, head):
        for module in (head, head.input_projection, head.spatial_projection, head.activation,
                       head.query_gate, head.output_projection):
            self.assertEqual(len(module._forward_hooks), 0)
            self.assertEqual(len(module._forward_pre_hooks), 0)

    def test_constant_gate_and_projection_stage_gains_are_read_only(self):
        for gate_value in (.1, .5):
            with self.subTest(gate=gate_value):
                head, model, inputs = head_case(hidden_dim=256)
                with torch.no_grad():
                    head.query_gate.bias.fill_(torch.logit(torch.tensor(gate_value / 2)).item())
                    head.output_projection.weight.zero_()
                    head.output_projection.weight[torch.arange(256), torch.arange(256) % 32] = 2.5
                    head.output_projection.bias.fill_(.1)
                expected_on = head(*inputs)
                with disabled_branch(model, 'spatial'):
                    expected_off = head(*inputs)
                state = {key: value.clone() for key, value in head.state_dict().items()}
                on, off, values = self.capture_pair(head, model, inputs, decompose=True)
                from tools.query_spatial_amplitude import STAGE_METRICS
                self.assertEqual(set(values), set(METRICS + STAGE_METRICS))
                torch.testing.assert_close(on, expected_on, rtol=0, atol=0)
                torch.testing.assert_close(off, expected_off, rtol=0, atol=0)
                native_gate = 2 * head.query_gate.bias.detach().sigmoid()
                gate = native_gate.double()[0]
                for key in ('gate_mean', 'gate_rms', 'gate_min', 'gate_max'):
                    torch.testing.assert_close(values[key], gate.expand(2, 3), rtol=0, atol=0)
                torch.testing.assert_close(values['gate_delta_gain'], gate.expand(2, 3))
                # Actual ON/OFF output differences include native FP32 rounding.
                torch.testing.assert_close(values['output_delta_gain'],
                                           torch.full((2, 3), 2.5).double(), rtol=1e-6, atol=0)
                torch.testing.assert_close(values['predicted_content_delta_rms'],
                                           values['gated_delta_rms'] * 2.5, rtol=0, atol=1e-15)
                for threshold, key in ((.01, 'gate_fraction_below_0_01'),
                                       (.1, 'gate_fraction_below_0_1')):
                    torch.testing.assert_close(values[key],
                                               (native_gate.double() < threshold).double().mean().expand(2, 3))
                for key in ('activation_delta_zero', 'gated_delta_zero'):
                    self.assertEqual(values[key].count_nonzero().item(), 0)
                for value in values.values():
                    self.assertEqual(value.shape, (2, 3))
                    self.assertEqual(value.dtype, torch.float64)
                    self.assertFalse(value.requires_grad)
                for key, value in state.items():
                    torch.testing.assert_close(head.state_dict()[key], value, rtol=0, atol=0)
                self.assert_no_hooks(head)

    def test_nonuniform_gate_gain_tracks_changed_channels_and_bias_cancels(self):
        head, model, inputs = head_case()
        desired_gate = torch.full((32,), .5)
        desired_gate[:2] = torch.tensor([.005, .05])
        with torch.no_grad():
            head.query_gate.bias.copy_(torch.logit(desired_gate / 2))
            head.spatial_projection.weight.zero_()
            head.spatial_projection.weight[0, 0] = .5
            head.output_projection.bias.fill_(10.)
        on, off, values = self.capture_pair(head, model, inputs, decompose=True)
        gate = 2 * head.query_gate.bias.detach().sigmoid()
        base = torch.full((2, 3, 32), 2.)
        ws = F.linear(F.layer_norm(inputs[2], (2,)), head.spatial_projection.weight.detach())
        delta_gated = ((F.gelu(base + ws) * gate).double()
                       - (F.gelu(base) * gate).double())
        prediction = F.linear(delta_gated, head.output_projection.weight.detach().double(), None)
        rms = lambda value: value.square().mean(-1).sqrt()
        torch.testing.assert_close(values['gate_delta_gain'], gate[0].double().expand(2, 3))
        self.assertLess(values['gate_delta_gain'].max().item(), values['gate_mean'].min().item() / 10)
        torch.testing.assert_close(values['predicted_content_delta_rms'], rms(prediction))
        torch.testing.assert_close(values['projection_roundoff_rms'],
                                   rms(on.double() - off.double() - prediction), rtol=0, atol=0)
        self.assertGreater(values['projection_roundoff_rms'].min().item(), 0)
        torch.testing.assert_close(values['gate_fraction_below_0_01'], torch.full((2, 3), 1 / 32).double())
        torch.testing.assert_close(values['gate_fraction_below_0_1'], torch.full((2, 3), 2 / 32).double())

    def test_zero_stage_changes_are_finite_and_mark_zero_denominators(self):
        head, model, inputs = head_case(zero_ws=True)
        _, _, values = self.capture_pair(head, model, inputs, decompose=True)
        for key in ('gated_delta_rms', 'gate_delta_gain', 'output_delta_gain',
                    'predicted_content_delta_rms', 'projection_roundoff_rms'):
            self.assertEqual(values[key].count_nonzero().item(), 0)
        for key in ('activation_delta_zero', 'gated_delta_zero'):
            torch.testing.assert_close(values[key], torch.ones(2, 3).double())
        for value in values.values():
            self.assertTrue(torch.isfinite(value).all())
        with torch.no_grad():
            head.input_projection.bias.zero_()
            head.spatial_projection.weight[:, 0] = 5e-14
        _, _, values = self.capture_pair(head, model, inputs, decompose=True)
        self.assertGreater(values['activation_delta_rms'].min().item(), 0)
        self.assertGreater(values['gated_delta_rms'].min().item(), 0)
        for key in ('activation_delta_zero', 'gated_delta_zero'):
            torch.testing.assert_close(values[key], torch.ones(2, 3).double())
        torch.testing.assert_close(values['gate_delta_gain'], values['gated_delta_rms'] / 1e-12)
        torch.testing.assert_close(values['output_delta_gain'], values['content_delta_rms'] / 1e-12)

    def test_stage_capture_rejects_changed_gate_and_removes_all_hooks(self):
        head, model, inputs = head_case()
        with torch.no_grad():
            head.query_gate.weight[:, 0] = 1.
        with self.assertRaisesRegex(ValueError, 'gate.*ON/OFF|ON/OFF.*gate'):
            with SpatialAmplitudeCapture(head, decompose=True) as capture:
                head(*inputs)
                capture.begin_off()
                with disabled_branch(model, 'spatial'):
                    head(inputs[0], -inputs[1], inputs[2])
                capture.result()
        self.assert_no_hooks(head)
        with self.assertRaisesRegex(RuntimeError, 'probe failure'):
            with SpatialAmplitudeCapture(head, decompose=True):
                head(*inputs)
                raise RuntimeError('probe failure')
        self.assert_no_hooks(head)

    def test_stage_summary_includes_optional_metrics_and_empty_groups(self):
        head, model, inputs = head_case()
        _, _, values = self.capture_pair(head, model, inputs, decompose=True)
        record = dict(amplitude={key: value[0].tolist() for key, value in values.items()},
                      query_indices=[1], matched_gt_area=[500.])
        for records in ([], [record]):
            summary = summarize_amplitude(records, decompose=True)
            self.assertEqual(set(summary['groups']['all_queries']['metrics']), set(values))
            self.assertEqual(summary['groups']['all_queries']['count'], 3 * len(records))
            self.assertIn('gate_delta_gain', summary['definitions'])
            self.assertIn('projection_roundoff_rms', summary['definitions'])
            self.assertIsNone(summary['groups']['matched_large']['metrics']['gate_mean']['mean'])

    def test_actual_head_matches_known_projection_and_residual_ratios(self):
        head, model, inputs = head_case()
        expected_on = head(*inputs)
        with disabled_branch(model, 'spatial'):
            expected_off = head(*inputs)
        state = {key: value.clone() for key, value in head.state_dict().items()}
        on, off, values = self.capture_pair(head, model, inputs)
        torch.testing.assert_close(on, expected_on, rtol=0, atol=0)
        torch.testing.assert_close(off, expected_off, rtol=0, atol=0)
        self.assertEqual(set(values), set(METRICS))
        base = torch.full((2, 3, 32), 2.)
        ws = .5 * F.layer_norm(inputs[2], (2,))[..., :1].expand_as(base)
        activation_on, activation_off = F.gelu(base + ws), F.gelu(base)
        rms = lambda value: value.double().square().mean(-1).sqrt()
        expected = dict(
            base_projection_rms=rms(base), ws_projection_rms=rms(ws),
            ws_to_base_ratio=rms(ws) / rms(base),
            activation_on_rms=rms(activation_on),
            activation_delta_rms=rms(activation_on.double() - activation_off.double()),
            content_on_rms=rms(on), content_off_rms=rms(off),
            content_delta_rms=rms(on.double() - off.double()), query_rms=rms(inputs[1]),
        )
        expected['activation_delta_ratio'] = expected['activation_delta_rms'] / expected['activation_on_rms']
        expected['content_delta_to_on_ratio'] = expected['content_delta_rms'] / expected['content_on_rms']
        expected['content_delta_to_query_ratio'] = expected['content_delta_rms'] / expected['query_rms']
        for key in METRICS:
            self.assertEqual(values[key].shape, (2, 3))
            self.assertEqual(values[key].dtype, torch.float64)
            self.assertEqual(values[key].device.type, 'cpu')
            self.assertFalse(values[key].requires_grad)
            torch.testing.assert_close(values[key], expected[key])
        self.assertGreater(values['content_delta_rms'].min().item(), 0)
        for key, value in state.items():
            torch.testing.assert_close(head.state_dict()[key], value, rtol=0, atol=0)
        self.assert_no_hooks(head)

    def test_zero_ws_has_zero_instantaneous_effect(self):
        head, model, inputs = head_case(zero_ws=True)
        on, off, values = self.capture_pair(head, model, inputs)
        torch.testing.assert_close(on, off, rtol=0, atol=0)
        self.assertGreater(values['content_on_rms'].min().item(), 0)
        for key in ('ws_projection_rms', 'ws_to_base_ratio', 'activation_delta_rms',
                    'activation_delta_ratio', 'content_delta_rms',
                    'content_delta_to_on_ratio', 'content_delta_to_query_ratio'):
            self.assertEqual(values[key].count_nonzero().item(), 0)

    def test_zero_denominators_use_documented_clamp(self):
        head, model, inputs = head_case()
        with torch.no_grad():
            head.input_projection.bias.zero_()
        inputs = (inputs[0], torch.zeros_like(inputs[1]), inputs[2])
        _, _, values = self.capture_pair(head, model, inputs)
        torch.testing.assert_close(values['ws_to_base_ratio'], values['ws_projection_rms'] / 1e-12)
        torch.testing.assert_close(values['content_delta_to_query_ratio'], values['content_delta_rms'] / 1e-12)
        for value in values.values():
            self.assertTrue(torch.isfinite(value).all())

    def test_context_removes_hooks_after_exception(self):
        head, _, inputs = head_case()
        with self.assertRaisesRegex(RuntimeError, 'probe failure'):
            with SpatialAmplitudeCapture(head):
                head(*inputs)
                raise RuntimeError('probe failure')
        self.assert_no_hooks(head)

    def test_missing_repeated_and_nonfinite_forwards_fail(self):
        for failure in ('missing_on', 'missing_off', 'repeat_on', 'repeat_off', 'nonfinite'):
            with self.subTest(failure=failure):
                head, model, inputs = head_case()
                with self.assertRaises((ValueError, RuntimeError)):
                    with SpatialAmplitudeCapture(head) as capture:
                        if failure == 'nonfinite':
                            with torch.no_grad():
                                head.input_projection.bias.fill_(float('nan'))
                        if failure != 'missing_on':
                            head(*inputs)
                        if failure == 'repeat_on':
                            head(*inputs)
                        capture.begin_off()
                        if failure != 'missing_off':
                            with disabled_branch(model, 'spatial'):
                                head(*inputs)
                                if failure == 'repeat_off':
                                    head(*inputs)
                        capture.result()
                self.assert_no_hooks(head)

    def test_summary_counts_all_queries_and_fixed_matched_size_groups(self):
        records = [
            dict(amplitude={key: [1., 2., 3., 100.] for key in METRICS},
                 query_indices=[2, 0, 1], matched_gt_area=[1023., 1024., 9216.]),
            dict(amplitude={key: [5., 9.] for key in METRICS},
                 query_indices=[1], matched_gt_area=[9215.]),
        ]
        summary = summarize_amplitude(records)
        self.assertEqual(summary['unique_images'], 2)
        self.assertEqual(summary['epsilon'], 1e-12)
        groups = summary['groups']
        expected = dict(all_queries=[1., 2., 3., 100., 5., 9.],
                        matched_pairs=[3., 1., 2., 9.], matched_small=[3.],
                        matched_medium=[1., 9.], matched_large=[2.])
        for name, data in expected.items():
            values = torch.tensor(data, dtype=torch.float64)
            self.assertEqual(groups[name]['count'], len(data))
            for key in METRICS:
                stats = groups[name]['metrics'][key]
                for stat, value in (('mean', values.mean()), ('median', values.quantile(.5)),
                                    ('p90', values.quantile(.9)), ('p99', values.quantile(.99)),
                                    ('max', values.max())):
                    self.assertAlmostEqual(stats[stat], value.item())

    def test_summary_empty_matches_and_images_have_explicit_zero_counts(self):
        record = dict(amplitude={key: [2.] for key in METRICS},
                      query_indices=[], matched_gt_area=[])
        for records in ([], [record]):
            summary = summarize_amplitude(records)
            self.assertEqual(summary['groups']['all_queries']['count'], len(records))
            group = summary['groups']['matched_pairs']
            self.assertEqual(group['count'], 0)
            self.assertEqual(group['metrics']['query_rms'],
                             dict(mean=None, median=None, p90=None, p99=None, max=None))


if __name__ == '__main__':
    unittest.main()
