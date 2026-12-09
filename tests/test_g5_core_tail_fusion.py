"""CPU checks for a reversible full G5 scoring/decoding tensor tail."""

from contextlib import ExitStack
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_all_layer_strip import make_model
from src.zoo.dfine.strip_probability_head import StripProbabilityHead
from tools.g5_cache_diagnostic import G5CacheDiagnostic
from tools.g5_decode_reuse import G5DecodeReuse
from tools.g5_fixed_geometry_cache import G5FixedGeometryCache
from tools.g5_scalar_validation_cache import G5ScalarValidationCache
from tools.g5_wide_band import WideBandEvidence
from tools.shared_g5_inference_fastpath import SharedG5InferenceFastpath
from tools.g5_core_tail_fusion import G5CoreTailFusion, restoration_stamp


class HeadModel(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.refiner = nn.Module()
        self.refiner.heads = nn.ModuleList([head])

    def forward(self, *args, **kwargs):
        return self.refiner.heads[0](*args, **kwargs)


class CoreTailFusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def fixture(self):
        head = StripProbabilityHead(4, 8, hidden_dim=8, normal_points=3,
            detach_inputs=False, query_fusion='channel_gate', use_log_prior=False)
        model = HeadModel(head).eval()
        with torch.no_grad():
            head.query_projection.weight.normal_(std=.08)
            head.score_head[-1].weight.normal_(std=.08)
        args = [torch.randn(1, 4, 12, 16), torch.randn(1, 3, 8),
                torch.tensor([[[.4, .5, .3, .2], [.6, .6, .2, .3], [.3, .4, .15, .2]]]),
                (64, 64), dict(pred_corners=torch.randn(1, 3, 20),
                    ref_points=torch.tensor([[[.5, .5, .2, .2], [.4, .5, .3, .2], [.3, .4, .2, .2]]]),
                    up=torch.tensor([.5]), reg_scale=torch.tensor([4.]))]
        return model, args

    def equal(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    def test_complete_head_valid_partial_invalid_and_all_invalid_match(self):
        cases = ('normal', 'query_nan', 'query_all_nan', 'source_inf', 'logits_nan',
                 'boxes_zero', 'refs_nan', 'up_empty', 'scale_zero', 'scale_nan', 'nonfinite_zero')
        for case in cases:
            with self.subTest(case=case), torch.no_grad():
                model, args = self.fixture()
                if case == 'query_nan':
                    args[1][0, 1] = float('nan')
                elif case == 'query_all_nan':
                    args[1].fill_(float('nan'))
                elif case == 'source_inf':
                    args[0][0, 0, 0, 0] = float('inf')
                elif case == 'logits_nan':
                    args[4]['pred_corners'][0, 1, 0] = float('nan')
                elif case == 'boxes_zero':
                    args[2][0, 1, 2] = 0.
                elif case == 'refs_nan':
                    args[4]['ref_points'][0, 1, 0] = float('nan')
                elif case == 'up_empty':
                    args[4]['up'] = torch.empty(0)
                elif case == 'scale_zero':
                    args[4]['reg_scale'].zero_()
                elif case == 'scale_nan':
                    args[4]['reg_scale'].fill_(float('nan'))
                elif case == 'nonfinite_zero':
                    model.refiner.heads[0].query_projection.bias[0] = float('inf')
                expected = model(*args)
                stamp = restoration_stamp(model)
                with G5CoreTailFusion(model) as fusion:
                    self.equal(model(*args), expected)
                    self.equal(model(*args), expected)
                    self.assertEqual(fusion.report()['layers'][0], dict(
                        core_calls=2, fused_query_projection=2, fused_score_head=2,
                        fused_head_decode=2, bypasses=0))
                self.assertEqual(restoration_stamp(model), stamp)
                self.assertNotIn('forward', vars(model.refiner.heads[0]))

    def fixed_stack(self, stack, model):
        stack.enter_context(WideBandEvidence(model, 2, image_size=(16, 24)))
        cache = stack.enter_context(G5CacheDiagnostic(model, 'shared_evidence'))
        stack.enter_context(SharedG5InferenceFastpath(model))
        stack.enter_context(G5ScalarValidationCache(model))
        decode = stack.enter_context(G5DecodeReuse(model))
        stack.enter_context(G5FixedGeometryCache(model, allow_fixed_inference_reference=True))
        return cache, decode

    def test_six_layers_keep_shared_evidence_and_decode_capture(self):
        model = make_model(checkpoint_strips=False, query_fusion='channel_gate',
                           use_log_prior=False).eval()
        with torch.no_grad():
            for head in model.refiner.heads:
                head.score_head[-1].weight.normal_(std=.03)
        images = torch.randn(1, 3, 16, 24)
        stamp = restoration_stamp(model)
        with ExitStack() as stack, torch.inference_mode():
            self.fixed_stack(stack, model)
            expected = model(images)
        with ExitStack() as stack, torch.inference_mode():
            fusion = stack.enter_context(G5CoreTailFusion(model))
            cache, decode = self.fixed_stack(stack, model)
            self.equal(model(images), expected)
            self.equal(model(images), expected)
            for row in fusion.report()['layers']:
                self.assertEqual(row, dict(core_calls=2, fused_query_projection=2,
                    fused_score_head=2, fused_head_decode=2, bypasses=0))
            for row in decode.report()['layers']:
                self.assertEqual(row, dict(pre_decodes=2, head_decodes=0,
                                          post_decodes_skipped=2, bypasses=0))
            for index, row in enumerate(cache.report()['layers']):
                self.assertEqual(row['query_projection_calls'], 0)
                self.assertEqual(row['score_head_calls'], 0)
                self.assertEqual(row['encode_calls'], 2 if index == 0 else 0)
                self.assertEqual(row['evidence_cache_hits'], 0 if index == 0 else 2)
        self.assertEqual(restoration_stamp(model), stamp)

    def test_training_grad_and_feedback_keep_native_forward(self):
        for case in ('training', 'grad', 'feedback'):
            with self.subTest(case=case):
                model, args = self.fixture()
                model.train(case == 'training')
                feedback = case == 'feedback'
                with torch.set_grad_enabled(case == 'grad'):
                    expected = model(*args, return_boundary_tokens=feedback)
                    with G5CoreTailFusion(model) as fusion:
                        self.equal(model(*args, return_boundary_tokens=feedback), expected)
                self.assertEqual(fusion.report()['layers'][0]['bypasses'], 1)
                self.assertEqual(fusion.report()['layers'][0]['core_calls'], 0)

    def test_exception_restores_and_next_context_recovers(self):
        model, args = self.fixture()
        stamp = restoration_stamp(model)
        with torch.no_grad():
            expected = model(*args)
            with self.assertRaisesRegex(RuntimeError, 'deliberate failure'):
                with G5CoreTailFusion(model) as fusion:
                    with patch.object(fusion, '_core', side_effect=RuntimeError('deliberate failure')):
                        model(*args)
            self.assertEqual(restoration_stamp(model), stamp)
            with G5CoreTailFusion(model):
                self.equal(model(*args), expected)

    def test_compile_is_dynamic_fullgraph_and_errors_are_not_hidden(self):
        model, args = self.fixture()
        with patch('torch.compile', side_effect=lambda function, **kwargs: function) as compile_call:
            with G5CoreTailFusion(model, compile_core=True), torch.no_grad():
                model(*args)
            self.assertEqual(compile_call.call_args.kwargs,
                             dict(backend='inductor', fullgraph=True, dynamic=True))
        with patch('torch.compile', return_value=lambda *args: (_ for _ in ()).throw(
                RuntimeError('compile failure'))):
            with G5CoreTailFusion(model, compile_core=True), torch.no_grad():
                with self.assertRaisesRegex(RuntimeError, 'compile failure'):
                    model(*args)

    def test_rejects_install_after_head_wrappers(self):
        model, _ = self.fixture()
        head = model.refiner.heads[0]
        with patch.object(head, 'forward', head.forward):
            with self.assertRaisesRegex(RuntimeError, 'before'):
                with G5CoreTailFusion(model):
                    pass
        with G5CoreTailFusion(model):
            pass

    def test_actual_dynamic_fullgraph_capture_on_cpu(self):
        model, args = self.fixture()
        with torch.no_grad():
            expected = model(*args)
            with G5CoreTailFusion(model, compile_core=True, backend='eager'):
                self.equal(model(*args), expected)
                args[1][0, 1] = float('nan')
                # The original head provides the independent eager reference.
                expected_invalid = StripProbabilityHead.forward(model.refiner.heads[0], *args)
                self.equal(model(*args), expected_invalid)


if __name__ == '__main__':
    unittest.main()
