"""Pure G5 tensor-block extraction and guarded compilation contracts."""

import ast
from copy import deepcopy
import importlib
import inspect
from pathlib import Path
import sys
import textwrap
import types
import unittest

import torch
from torch import nn

from src.zoo.dfine import strip_probability_head as heads


# Original forward statements, before extraction into the two helpers.
LEGACY_INPUTS = '''
edges = torch.cat((
    safe_boxes[:, :2] - safe_boxes[:, 2:] / 2,
    safe_boxes[:, :2] + safe_boxes[:, 2:] / 2,
), -1)
normal_scale = safe_boxes[:, 2:].repeat(1, 2)
offsets = ((positions - edges[..., None]) / normal_scale[..., None]).nan_to_num(
    nan=0.0, posinf=0.0, neginf=0.0
)
if self.query_fusion == "channel_gate":
    candidate_features = candidate_features * (1.0 + query_features.tanh())
    input_features = (candidate_features, edge_features, offsets[..., None])
else:
    input_features = (
        candidate_features, query_features, edge_features, offsets[..., None],
    )
if self.use_log_prior:
    log_prior = prior.log_softmax(-1).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    input_features += (log_prior[..., None],)
inputs = torch.cat(input_features, -1)
'''
LEGACY_RESIDUAL = '''
correction_valid = candidate_valid & input_valid[:, None, None]
calibrated = prior + torch.where(correction_valid, delta, torch.zeros_like(delta)) + zero
'''


def legacy_forward():
    """Use the complete real forward, replacing helper calls by original code."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(heads.StripProbabilityHead.forward)))
    replacements = {'_build_score_inputs': LEGACY_INPUTS,
                    '_apply_score_residual': LEGACY_RESIDUAL}

    class RestoreOriginal(ast.NodeTransformer):
        replaced = 0

        def visit_Assign(self, node):
            if (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                    and node.value.func.id in replacements):
                self.replaced += 1
                return ast.parse(replacements[node.value.func.id]).body
            return self.generic_visit(node)

    restore = RestoreOriginal()
    tree = ast.fix_missing_locations(restore.visit(tree))
    if restore.replaced != 2:
        raise AssertionError('Expected exactly two extracted pure tensor calls')
    namespace = dict(vars(heads))
    exec(compile(tree, '<original-g5-blocks>', 'exec'), namespace)
    return namespace['forward']


class HeadModel(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.refiner = nn.Module()
        self.refiner.heads = nn.ModuleList([head])

    def forward(self, *args, **kwargs):
        return self.refiner.heads[0](*args, **kwargs)


class LocalTensorFusionTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(hasattr(heads, '_build_score_inputs'), 'G5 input helper is not extracted')
        self.assertTrue(hasattr(heads, '_apply_score_residual'), 'G5 residual helper is not extracted')
        self.fusion = importlib.import_module('tools.g5_local_tensor_fusion')
        torch.manual_seed(51)

    def equal(self, actual, expected):
        if isinstance(actual, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in actual:
                self.equal(actual[key], expected[key])
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    def fixture(self, query_fusion='channel_gate', use_log_prior=False):
        head = heads.StripProbabilityHead(4, 8, hidden_dim=8, detach_inputs=False,
            query_fusion=query_fusion, use_log_prior=use_log_prior, normal_points=3).eval()
        with torch.no_grad():
            head.query_projection.weight.normal_(std=.08)
            head.score_head[-1].weight.normal_(std=.08)
        inputs = [torch.randn(1, 4, 12, 16), torch.randn(1, 3, 8),
                  torch.tensor([[[.4, .5, .3, .2], [.6, .6, .2, .3], [.3, .4, .15, .2]]]),
                  (64, 64), dict(pred_corners=torch.randn(1, 3, 20),
                      ref_points=torch.tensor([[[.5, .5, .2, .2], [.4, .5, .3, .2], [.3, .4, .2, .2]]]),
                      up=torch.tensor([.5]), reg_scale=torch.tensor([4.]))]
        return head, inputs

    def test_complete_head_matches_original_with_feedback_and_branches(self):
        for fusion in ('channel_gate', 'concat'):
            for log_prior in (False, True):
                for feedback in (False, True):
                    with self.subTest(fusion=fusion, log_prior=log_prior, feedback=feedback):
                        head, args = self.fixture(fusion, log_prior)
                        reference = deepcopy(head)
                        reference.forward = types.MethodType(legacy_forward(), reference)
                        with torch.no_grad():
                            self.equal(head(*args, return_boundary_tokens=feedback),
                                       reference(*args, return_boundary_tokens=feedback))

    def test_complete_head_nonfinite_and_invalid_masks_match(self):
        for field in ('query', 'feature', 'logits', 'boxes', 'refs'):
            with self.subTest(field=field):
                head, args = self.fixture(use_log_prior=True)
                selected = {'query': args[1], 'feature': args[0], 'logits': args[4]['pred_corners'],
                            'boxes': args[2], 'refs': args[4]['ref_points']}[field]
                selected.reshape(-1)[0] = float('nan')
                reference = deepcopy(head)
                reference.forward = types.MethodType(legacy_forward(), reference)
                with torch.no_grad():
                    self.equal(head(*args, return_boundary_tokens=True),
                               reference(*args, return_boundary_tokens=True))

    def test_full_forward_gradients_match_original(self):
        for fusion in ('channel_gate', 'concat'):
            head, args = self.fixture(fusion, True)
            head.train()
            reference, original_args = deepcopy(head), deepcopy(args)
            reference.forward = types.MethodType(legacy_forward(), reference)
            for tensor in (args[0], args[1], args[4]['pred_corners'],
                           original_args[0], original_args[1], original_args[4]['pred_corners']):
                tensor.requires_grad_(True)
            actual, expected = head(*args), reference(*original_args)
            self.equal(actual, expected)
            for values in (actual, expected):
                (values['pred_boxes'].sum() + values['calibrated_corners'].square().mean()).backward()
            for (name, parameter), (_, original) in zip(head.named_parameters(), reference.named_parameters()):
                self.assertEqual(parameter.grad is None, original.grad is None, name)
                if parameter.grad is not None:
                    self.equal(parameter.grad, original.grad)
            for tensor, original in ((args[0], original_args[0]), (args[1], original_args[1]),
                                     (args[4]['pred_corners'], original_args[4]['pred_corners'])):
                self.equal(tensor.grad, original.grad)

    def test_eager_backend_traces_both_pure_helpers_as_full_graphs(self):
        # CPU tracing is a compiler-compatibility check, never a GPU speed result.
        inputs = (torch.randn(3, 4, 5, 8), torch.randn(3, 4, 5, 8),
                  torch.randn(3, 4, 5, 8), torch.randn(3, 4, 5),
                  torch.rand(3, 4) + .1, torch.randn(3, 4, 5), 'channel_gate', True)
        residual = (inputs[5], torch.randn(3, 4, 5), torch.ones(3, 4, 5, dtype=torch.bool),
                    torch.tensor([True, False, True]), torch.tensor(0.))
        for helper, args in ((heads._build_score_inputs, inputs), (heads._apply_score_residual, residual)):
            compiled = torch.compile(helper, backend='eager', fullgraph=True, dynamic=False)
            expected, actual = helper(*args), compiled(*args)
            if isinstance(expected, tuple):
                for a, e in zip(actual, expected):
                    self.equal(a, e)
            else:
                self.equal(actual, expected)

    def test_cpu_bypass_and_context_restoration_on_exception(self):
        head, args = self.fixture()
        model = HeadModel(head).eval()
        before = self.fusion.restoration_stamp(model)
        with torch.no_grad():
            expected = model(*args)
            with self.assertRaisesRegex(RuntimeError, 'deliberate'):
                with self.fusion.G5LocalTensorFusion(model) as context:
                    self.equal(model(*args), expected)
                    raise RuntimeError('deliberate')
        self.assertEqual(self.fusion.restoration_stamp(model), before)
        self.assertEqual(context.report()['helpers'], {
            name: dict(compiled_calls=0, bypasses=1) for name in ('score_inputs', 'calibration')})
        with self.fusion.G5LocalTensorFusion(model):
            self.assertNotEqual(self.fusion.restoration_stamp(model), before)
        self.assertEqual(self.fusion.restoration_stamp(model), before)


if __name__ == '__main__':
    unittest.main()
