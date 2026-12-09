"""CPU equivalence checks using the archived six-head G5 implementation."""

import importlib
import json
from pathlib import Path
import sys
import unittest

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_shared_ap30.3292_20261209/source')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SOURCE))
from src.zoo.dfine.strip_probability_head import StripProbabilityHead
from tools.g5_cache_diagnostic import G5CacheDiagnostic


class SixHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.refiner = nn.Module()
        self.refiner.heads = nn.ModuleList([
            StripProbabilityHead(4, 4, hidden_dim=4, num_points=3,
                                 query_chunk_size=2, query_fusion='channel_gate')
            for _ in range(6)
        ])
        for head in self.refiner.heads:
            nn.init.normal_(head.score_head[-1].weight, std=0.03)
            nn.init.normal_(head.query_projection.weight, std=0.1)
        self.up = nn.Parameter(torch.tensor([0.5]), requires_grad=False)
        self.reg_scale = nn.Parameter(torch.tensor([4.0]), requires_grad=False)
        self.fail_after_first = False
        self.after_first = None

    def forward(self, feature, queries, boxes, corners):
        results = []
        for index, head in enumerate(self.refiner.heads):
            results.append(head(feature, queries + index * 0.1, boxes, (64, 64), {
                'pred_corners': corners * (1 + index * 0.1), 'ref_points': boxes,
                'up': self.up, 'reg_scale': self.reg_scale,
            }))
            if index == 0:
                if self.fail_after_first:
                    raise RuntimeError('deliberate failure')
                if self.after_first is not None:
                    self.after_first()
        return results


def inputs(case='normal'):
    feature = torch.randn(2, 4, 5, 6)
    queries = torch.randn(2, 3, 4)
    boxes = torch.tensor([[[0.4, 0.45, 0.2, 0.25], [0.55, 0.6, 0.3, 0.2],
                           [0.65, 0.3, 0.25, 0.2]]]).repeat(2, 1, 1)
    corners = torch.linspace(-0.4, 0.5, 132).repeat(2, 3, 1)
    if case == 'all_invalid':
        boxes[..., 2:] = -1
    elif case == 'mixed':
        queries[0, 1, 0] = float('nan')
        corners[0, 2, 0] = float('inf')
        feature[1, 0, 0, 0] = float('-inf')
        boxes[1, 1, 0] = float('nan')
    elif case == 'empty':
        queries, boxes, corners = queries[:, :0], boxes[:, :0], corners[:, :0]
    return feature, queries, boxes, corners


class SharedG5InferenceFastpathTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT / 'tools/shared_g5_inference_fastpath.py').is_file(),
                        'Shared G5 inference fastpath is not implemented')
        self.Fastpath = importlib.import_module(
            'tools.shared_g5_inference_fastpath').SharedG5InferenceFastpath
        torch.manual_seed(19)
        self.model = SixHeads().eval()

    def assert_outputs_equal(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for left, right in zip(actual, expected):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                torch.testing.assert_close(left[key], right[key], rtol=0, atol=0,
                                           equal_nan=True, msg=key)

    def test_complete_outputs_all_cases_and_switches(self):
        for case in ('normal', 'all_invalid', 'mixed', 'empty'):
            data = inputs(case)
            with G5CacheDiagnostic(self.model, 'shared_evidence'), torch.inference_mode():
                expected = self.model(*data)
            for support, zero in ((False, False), (True, False), (False, True), (True, True)):
                with self.subTest(case=case, support=support, zero=zero):
                    # Installation happens outside inference_mode, as in the runner.
                    with G5CacheDiagnostic(self.model, 'shared_evidence'), \
                            self.Fastpath(self.model, support, zero) as fastpath:
                        with torch.inference_mode():
                            actual = self.model(*data)
                            second = self.model(*data)
                        self.assert_outputs_equal(actual, expected)
                        self.assert_outputs_equal(second, expected)
                        report = fastpath.report()
                        self.assertEqual(json.loads(json.dumps(report)), report)
                        self.assertEqual(report['forwards'], 2)
                        self.assertEqual(report['zero']['builds'], 6 if zero else 12)
                        if case == 'normal':
                            self.assertEqual(report['support']['builds'], 2 if support else 24)
                            self.assertEqual(report['support']['cache_hits'], 22 if support else 0)
                        report['support']['builds'] = -1
                        self.assertGreaterEqual(fastpath.report()['support']['builds'], 0)

    def test_zero_parameter_version_replacement_and_nonfinite_values(self):
        head = self.model.refiner.heads[0]
        with self.Fastpath(self.model) as fastpath, torch.no_grad():
            initial = head.zero_loss()
            self.assertIs(head.zero_loss(), initial)
            parameter = head.projection.weight
            parameter.reshape(-1)[0] = float('inf')
            self.assertTrue(torch.isnan(head.zero_loss()))
            parameter.reshape(-1)[0] = 0
            self.assertEqual(head.zero_loss().item(), 0)
            head.projection.weight = nn.Parameter(parameter.clone())
            self.assertEqual(head.zero_loss().item(), 0)
            self.assertEqual(fastpath.report()['layers'][0]['builds'], 4)
        data = inputs()
        for value in (float('nan'), float('inf'), float('-inf')):
            with torch.no_grad():
                head.projection.weight.reshape(-1)[0] = value
            with G5CacheDiagnostic(self.model, 'shared_evidence'), torch.inference_mode():
                expected = self.model(*data)
            with G5CacheDiagnostic(self.model, 'shared_evidence'), \
                    self.Fastpath(self.model), torch.inference_mode():
                self.assert_outputs_equal(self.model(*data), expected)
                self.assert_outputs_equal(self.model(*data), expected)

    def test_support_version_changes_within_forward_and_between_forwards(self):
        data = inputs()
        self.model.after_first = lambda: self.model.up.add_(0.125)
        with torch.no_grad():
            expected = self.model(*data)
            self.model.up.fill_(0.5)
        with self.Fastpath(self.model) as fastpath, torch.no_grad():
            self.assert_outputs_equal(self.model(*data), expected)
            self.assertEqual(fastpath.report()['support']['builds'], 2)
            self.model.after_first = None
            self.model.up.fill_(0.75)
            actual = self.model(*data)
            self.assertEqual(fastpath.report()['support']['builds'], 3)
        with torch.no_grad():
            self.assert_outputs_equal(actual, self.model(*data))

    def test_archived_integer_scale_conversion_and_source_invalidation(self):
        # The real YAML uses reg_scale: 4, so this parameter is int64.
        self.model.reg_scale = nn.Parameter(torch.tensor([4]), requires_grad=False)
        for case in ('normal', 'all_invalid', 'mixed', 'empty'):
            data = inputs(case)
            with G5CacheDiagnostic(self.model, 'shared_evidence'), torch.inference_mode():
                expected = self.model(*data)
            with G5CacheDiagnostic(self.model, 'shared_evidence'), \
                    self.Fastpath(self.model) as fastpath, torch.inference_mode():
                self.assert_outputs_equal(self.model(*data), expected)
                if case == 'normal':
                    self.assertEqual(fastpath.report()['support']['builds'], 1)
                    self.assertEqual(fastpath.report()['support']['cache_hits'], 11)
                    self.assertEqual(fastpath.report()['support']['bypasses'], 0)
            self.assertEqual(self.model.reg_scale.dtype, torch.int64)

        data = inputs()
        self.model.after_first = lambda: self.model.reg_scale.add_(1)
        with torch.inference_mode():
            expected = self.model(*data)
            self.model.reg_scale.fill_(4)
        with self.Fastpath(self.model) as fastpath, torch.inference_mode():
            self.assert_outputs_equal(self.model(*data), expected)
            self.assertEqual(fastpath.report()['support']['builds'], 2)
            self.model.after_first = None
            self.model.reg_scale.fill_(6)
            actual = self.model(*data)
            self.assertEqual(fastpath.report()['support']['builds'], 3)
        with torch.inference_mode():
            self.assert_outputs_equal(actual, self.model(*data))

    def test_head_conversion_preserves_distribution_and_bypasses_unversioned_source(self):
        head = self.model.refiner.heads[0]
        data = inputs()
        distribution = {'pred_corners': data[3], 'ref_points': data[2],
                        'up': self.model.up, 'reg_scale': torch.tensor([4])}
        original_values = dict(distribution)
        self.model.forward = lambda: head(*data[:3], (64, 64), distribution)
        with self.Fastpath(self.model) as fastpath, torch.inference_mode():
            self.model()
            self.assertEqual(fastpath.report()['support']['builds'], 1)
            self.assertEqual(fastpath.report()['support']['cache_hits'], 1)
        self.assertTrue(all(distribution[name] is value
                            for name, value in original_values.items()))
        with torch.inference_mode():
            distribution['reg_scale'] = torch.tensor([4])
            with self.Fastpath(self.model) as fastpath:
                self.model()
                distribution['reg_scale'].fill_(5)
                actual = self.model()
                self.assertEqual(fastpath.report()['support']['bypasses'], 4)
            expected = self.model()
        self.assert_outputs_equal([actual], [expected])

    def test_support_keys_cover_views_shape_dtype_and_inference_bypass(self):
        module = sys.modules[StripProbabilityHead.__module__]
        original = module.weighting_function
        values = torch.tensor([0.5, 0.75])
        scale = torch.tensor([4.0])
        with torch.inference_mode():
            inference_up = torch.tensor([0.5])
        calls = [(32, values[:1], scale), (32, values[:1].detach(), scale),
                 (32, values[1:], scale), (16, values[:1], scale),
                 (32, values[:1].double(), scale.double()),
                 (32, inference_up, scale), (32, inference_up, scale)]
        self.model.forward = lambda: [module.weighting_function(*args) for args in calls]
        with torch.no_grad():
            expected = [original(*args) for args in calls]
        with self.Fastpath(self.model) as fastpath, torch.inference_mode():
            actual = self.model()
            self.assertEqual(fastpath.report()['support'], {
                'calls': 7, 'builds': 6, 'cache_hits': 1, 'bypasses': 2})
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)

    def test_exception_clears_cache_and_restores_outer_context(self):
        module = sys.modules[StripProbabilityHead.__module__]
        prediction_module = sys.modules[module.PredictionStripHead.__module__]
        original_functions = (module.weighting_function, prediction_module.weighting_function)
        original_forward = self.model.forward
        original_zeros = [head.zero_loss for head in self.model.refiner.heads]
        data = inputs()
        with G5CacheDiagnostic(self.model, 'shared_evidence'):
            outer_forward = self.model.forward
            with self.assertRaisesRegex(RuntimeError, 'deliberate failure'):
                with self.Fastpath(self.model) as fastpath, torch.no_grad():
                    self.model.fail_after_first = True
                    self.model(*data)
            self.assertIs(self.model.forward, outer_forward)
            self.assertFalse(fastpath._support_cache)
            self.assertFalse(fastpath._zero_cache)
            self.assertFalse(fastpath._input_cache)
            self.model.fail_after_first = False
            with self.Fastpath(self.model) as fresh, torch.no_grad():
                self.model(*data)
                self.assertEqual(fresh.report()['support']['builds'], 1)
        self.assertEqual(self.model.forward, original_forward)
        self.assertEqual([head.zero_loss for head in self.model.refiner.heads], original_zeros)
        self.assertEqual((module.weighting_function, prediction_module.weighting_function),
                         original_functions)
        self.assertNotIn('forward', vars(self.model))
        self.assertTrue(all('zero_loss' not in vars(head) for head in self.model.refiner.heads))

    def test_eval_and_forward_grad_guards(self):
        self.model.train()
        with self.assertRaisesRegex(RuntimeError, 'eval'):
            with self.Fastpath(self.model):
                pass
        self.model.eval()
        with self.Fastpath(self.model):
            with self.assertRaisesRegex(RuntimeError, 'grad'):
                self.model(*inputs())
            with self.assertRaisesRegex(RuntimeError, 'grad'):
                self.model.refiner.heads[0].zero_loss()
            self.model.train()
            with self.assertRaisesRegex(RuntimeError, 'eval'), torch.no_grad():
                self.model(*inputs())


if __name__ == '__main__':
    unittest.main()
