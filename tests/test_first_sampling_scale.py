"""CPU coverage for fixed-weight, post-tanh first-sampling amplitude trials."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from tools import evaluate_boundary_first_sampling as runner


def metrics(value):
    return {'coco_eval_bbox': [value + i / 100 for i in range(12)]}


class FirstSamplingScaleTests(unittest.TestCase):
    def test_real_model_scales_only_bounded_first_sampling_output(self):
        from tests.test_boundary_first_sampling import BoundaryFirstSamplingTest

        model = BoundaryFirstSamplingTest().make_model().eval()
        with torch.no_grad():
            model.first_sampling_head.projection.weight.normal_(std=.5)
        state = {key: value.clone() for key, value in model.state_dict().items()}
        images = torch.randn(1, 16, 160, 192)
        observed = {}
        model.first_sampling_observer = lambda event, payload: observed.update({event: payload})
        with torch.no_grad():
            baseline_output = model(images)
        baseline = dict(observed)
        self.assertGreater(baseline['sampling_input']['delta_pixels'].abs().max(), 1.5)
        for scale in (1., .5, 1.5):
            with self.subTest(scale=scale):
                handle = runner.install_sampling_scale(model, scale)
                try:
                    if scale == 1.:
                        self.assertIsNone(handle)
                    observed.clear()
                    with torch.no_grad(), patch.object(
                            model.frontend, '_structured_boundary_evidence',
                            wraps=model.frontend._structured_boundary_evidence) as evidence:
                        output = model(images)
                    self.assertEqual(evidence.call_count, 1)
                    for key in ('content', 'boxes_unact', 'selected_indices', 'evidence'):
                        torch.testing.assert_close(observed['sampling_input'][key],
                                                   baseline['sampling_input'][key], rtol=0, atol=0)
                    expected = baseline['sampling_input']['delta_pixels'] * scale
                    torch.testing.assert_close(observed['sampling_input']['delta_pixels'],
                                               expected, rtol=0, atol=0)
                    self.assertLessEqual(expected.abs().max(), 2 * scale)
                    attn = observed['first_attention']
                    for key in ('attention_weights', 'original_locations'):
                        torch.testing.assert_close(attn[key], baseline['first_attention'][key],
                                                   rtol=0, atol=0)
                    torch.testing.assert_close(attn['locations'][..., :3, :],
                        attn['original_locations'][..., :3, :] + expected / torch.tensor([192, 160]),
                        rtol=0, atol=0)
                    torch.testing.assert_close(attn['locations'][..., 3:, :],
                        baseline['first_attention']['locations'][..., 3:, :], rtol=0, atol=0)
                    if scale == 1.:
                        for key in output:
                            torch.testing.assert_close(output[key], baseline_output[key], rtol=0, atol=0)
                    model.first_sampling_enabled = False
                    observed.clear()
                    with torch.no_grad():
                        model(images)
                    self.assertEqual(observed['sampling_input']['delta_pixels'].count_nonzero(), 0)
                finally:
                    model.first_sampling_enabled = True
                    if handle is not None:
                        handle.remove()
        self.assertEqual(model.first_sampling_head.max_pixels, 2.)
        self.assertEqual(set(model.state_dict()), set(state))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, state[key], rtol=0, atol=0)

    def test_actual_displacement_bound_uses_scaled_maximum(self):
        from tests.test_evaluate_boundary_first_sampling import snapshot

        off, on = snapshot(), snapshot()
        on['delta_pixels'].fill_(2.8)
        on['locations'][..., :3, :] += torch.tensor([2.8 / 640, 2.8 / 320])
        checks, _ = runner.compare_sampling(on, off, (320, 640), max_sampling_delta_pixels=3.)
        self.assertTrue(all(checks.values()), checks)
        checks, _ = runner.compare_sampling(on, off, (320, 640), max_sampling_delta_pixels=2.)
        self.assertFalse(checks['sampling_displacement_within_bound'])

    def test_alpha_one_keeps_checkpoint_reproduction_and_scaled_on_does_not(self):
        loaded = dict(reproduction_required=True, expected_metrics=metrics(.3))
        self.assertTrue(runner.enabled_metric_report(metrics(.3), loaded)['enabled_matches_checkpoint'])
        self.assertFalse(runner.enabled_metric_report(metrics(.4), loaded)['enabled_matches_checkpoint'])
        for scale in (.5, 1.5):
            result = runner.enabled_metric_report(metrics(.4), loaded, scale)
            self.assertIsNone(result['enabled_matches_checkpoint'])
            self.assertFalse(result['enabled_reproduction_required'])
        raw = dict(reproduction_required=False, expected_metrics=None)
        self.assertIsNone(runner.enabled_metric_report(metrics(.4), raw)['enabled_matches_checkpoint'])

    def test_reference_off_reproduces_all_twelve_and_reports_on_delta(self):
        reference = dict(enabled_metrics=metrics(.3), disabled_metrics=metrics(.2))
        result = runner.reference_metric_report(metrics(.4), metrics(.2), reference)
        self.assertTrue(result['baseline_reproduced'])
        self.assertEqual(result['reference_enabled_metrics'], metrics(.3))
        for difference in result['enabled_minus_reference_enabled']['all_12']:
            self.assertAlmostEqual(difference, 10.)
        wrong_off = metrics(.2)
        wrong_off['coco_eval_bbox'][-1] += 2 * runner.METRIC_TOLERANCE
        self.assertFalse(runner.reference_metric_report(metrics(.4), wrong_off, reference)['baseline_reproduced'])
        # The scaled ON may differ; reproducing reference ON in OFF is invalid.
        self.assertFalse(runner.reference_metric_report(metrics(.4), metrics(.3), reference)['baseline_reproduced'])

    def test_reference_requires_original_passed_epoch83_same_checkpoint_and_component(self):
        loaded = dict(epoch=83, component='ema.module', expected_metrics=metrics(.3))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'best.pth'
            path = Path(directory) / 'reference.json'
            reference = dict(passed=True, checkpoint=str(checkpoint), component='ema',
                checkpoint_load=loaded, enabled_matches_checkpoint=True,
                enabled_metrics=metrics(.3), disabled_metrics=metrics(.2))
            path.write_text(json.dumps(reference))
            self.assertEqual(runner.load_reference_ablation(path, checkpoint, 'ema', loaded), reference)
            invalid = [dict(passed=False), dict(checkpoint=str(checkpoint.with_name('other.pth'))),
                       dict(component='model'), dict(sampling_scale=.5),
                       dict(checkpoint_load=dict(loaded, epoch=82)),
                       dict(checkpoint_load=dict(loaded, component='model')),
                       dict(enabled_matches_checkpoint=False), dict(enabled_metrics=metrics(.4)),
                       dict(disabled_metrics={'coco_eval_bbox': [.2] * 11})]
            for update in invalid:
                with self.subTest(update=update):
                    bad = deepcopy(reference)
                    bad.update(update)
                    path.write_text(json.dumps(bad))
                    with self.assertRaises(ValueError):
                        runner.load_reference_ablation(path, checkpoint, 'ema', loaded)
            path.write_text(json.dumps(reference))
            with self.assertRaises(ValueError):
                runner.load_reference_ablation(path, checkpoint, 'ema', dict(loaded, epoch=82))


if __name__ == '__main__':
    unittest.main()
