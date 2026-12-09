import importlib
import math
import unittest

import torch


class FastpathValidationTests(unittest.TestCase):
    def setUp(self):
        self.entry = importlib.import_module('tools.validate_shared_g5_fastpath')

    def test_complete_head_comparison_checks_masks_and_equal_nans(self):
        left = {'boxes': torch.tensor([float('nan'), 1.]), 'valid': torch.tensor([False, True])}
        right = {key: value.clone() for key, value in left.items()}
        self.assertTrue(self.entry.compare_tree(left, right)['exact'])
        right['valid'][0] = True
        self.assertFalse(self.entry.compare_tree(left, right)['exact'])
        right = dict(left, extra=torch.tensor(0.))
        self.assertFalse(self.entry.compare_tree(left, right)['exact'])

    def test_state_stamp_detects_buffer_mutation_without_copying_weights(self):
        model = torch.nn.Linear(2, 2)
        model.register_buffer('counter', torch.zeros(1))
        original = self.entry.state_stamp(model)
        self.assertEqual(original, self.entry.state_stamp(model))
        model.counter.add_(1)
        self.assertNotEqual(original, self.entry.state_stamp(model))

    def test_close_comparison_uses_field_tolerance_but_masks_are_exact(self):
        left = {'pred_boxes': torch.zeros(2), 'pred_logits': torch.zeros(2),
                'calibrated_corners': torch.tensor([float('nan'), 1.]),
                'mask': torch.tensor([False])}
        right = {key: value.clone() for key, value in left.items()}
        right['pred_boxes'][0] = 5e-6
        right['pred_logits'][0] = 5e-5
        right['calibrated_corners'][1] += 5e-5
        result = self.entry.compare_tree(left, right)
        self.assertFalse(result['exact'])
        self.assertTrue(result['close'])
        self.assertGreater(result['leaves']['$.pred_logits']['max_abs'], 0)
        right['mask'][0] = True
        self.assertFalse(self.entry.compare_tree(left, right)['close'])
        right['mask'][0] = False
        right['calibrated_corners'][0] = 0.
        self.assertFalse(self.entry.compare_tree(left, right)['close'])

    def test_state_stamp_detects_equal_value_parameter_replacement(self):
        model = torch.nn.Linear(2, 2)
        original = self.entry.state_stamp(model)
        model.weight = torch.nn.Parameter(model.weight.detach().clone())
        self.assertNotEqual(original, self.entry.state_stamp(model))

    def test_fastest_selection_excludes_failed_equivalence(self):
        cases = [dict(mode='baseline', chunk_size=32, passed=True, comparison_passed=True, mean_ms=10.),
                 dict(mode='support', chunk_size=32, passed=True, comparison_passed=False, mean_ms=1.),
                 dict(mode='both', chunk_size=300, passed=True, comparison_passed=True, mean_ms=7.)]
        self.assertEqual(self.entry.select_fastest(cases)['mode'], 'both')
        cases[-1]['passed'] = False
        self.assertEqual(self.entry.select_fastest(cases)['mode'], 'baseline')

    def test_fastest_selection_rejects_nonfinite_latency(self):
        cases = [dict(mode='baseline', chunk_size=32, passed=True,
                      comparison_passed=True, mean_ms=10.),
                 dict(mode='both', chunk_size=32, passed=True,
                      comparison_passed=True, mean_ms=math.nan)]
        self.assertEqual(self.entry.select_fastest(cases)['mode'], 'baseline')
        cases[0]['passed'] = False
        with self.assertRaises(ValueError):
            self.entry.select_fastest(cases)

    def test_winner_must_beat_both_baselines_including_ties(self):
        cases = [dict(mode='baseline', passed=True, comparison_passed=True, mean_ms=10.),
                 dict(mode='both', passed=True, comparison_passed=True, mean_ms=9.),
                 dict(mode='baseline', passed=True, comparison_passed=True, mean_ms=8.)]
        self.assertEqual(self.entry.select_fastest(cases)['mode'], 'baseline')
        cases[1]['mean_ms'] = 8.
        self.assertEqual(self.entry.select_fastest(cases)['mode'], 'baseline')
        cases[1]['mean_ms'] = 7.
        self.assertEqual(self.entry.select_fastest(cases)['mode'], 'both')

    def test_fastpath_effectiveness_rejects_bypass_and_repeated_zero_builds(self):
        report = dict(forwards=331, support=dict(cache_hits=3641),
                      zero=dict(calls=1986, builds=6, cache_hits=1980, bypasses=0))
        self.assertTrue(self.entry.fastpath_effective(None, 'baseline', 331, benchmark=True))
        self.assertTrue(self.entry.fastpath_effective(report, 'both', 331, benchmark=True))
        report['support']['cache_hits'] = 0
        self.assertFalse(self.entry.fastpath_effective(report, 'support', 331))
        report['support']['cache_hits'] = 3641
        report['zero'].update(builds=12, cache_hits=1974)
        self.assertFalse(self.entry.fastpath_effective(report, 'zero', 331, benchmark=True))

    def test_baseline_installs_no_fastpath_wrapper(self):
        model = torch.nn.Linear(2, 2).eval()
        original = model.forward
        with self.entry.fastpath_context(model, 'baseline') as fastpath:
            self.assertIsNone(fastpath)
            self.assertEqual(model.forward, original)
            self.assertNotIn('forward', vars(model))

    def test_capture_and_context_checks_integrate_with_all_five_cases(self):
        from tests.test_shared_g5_inference_fastpath import SixHeads, inputs, G5CacheDiagnostic
        model, data = SixHeads().eval(), inputs()
        model.reg_scale = torch.nn.Parameter(torch.tensor([4], dtype=torch.int64), requires_grad=False)
        for head in model.refiner.heads:
            head.query_chunk_size = 32
        state = self.entry.state_stamp(model)
        context = self.entry.restoration_stamp(model)
        reference = None
        for mode, chunk in self.entry.CASES:
            with self.entry.stage1.query_chunks(model, chunk), \
                    G5CacheDiagnostic(model, 'shared_evidence'), \
                    self.entry.fastpath_context(model, mode) as fastpath, \
                    self.entry.capture_heads(model) as heads, torch.inference_mode():
                model(*data)
            self.assertEqual(set(heads), set(range(6)))
            if reference is None:
                reference = heads
            self.assertTrue(self.entry.compare_tree(reference, heads)['exact'])
            self.assertEqual(self.entry.state_stamp(model), state)
            self.assertEqual(self.entry.restoration_stamp(model), context)
            self.assertTrue(self.entry.fastpath_effective(
                fastpath.report() if fastpath else None, mode, 1))
        model.fail_after_first = True
        with self.assertRaisesRegex(RuntimeError, 'deliberate failure'):
            with self.entry.capture_heads(model), torch.inference_mode():
                model(*data)
        self.assertTrue(all(not head._forward_hooks for head in model.refiner.heads))


if __name__ == '__main__':
    unittest.main()
