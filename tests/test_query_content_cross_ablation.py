"""Cross-ablation swaps raw heads without reordering decoder query slots."""
import importlib
import unittest

import torch
from torch import nn


def runner():
    return importlib.import_module('tools.evaluate_query_content_cross_ablation')


def predictions(enabled):
    return dict(pred_boxes=torch.tensor([[[.1, .2, .3, .4], [.5, .6, .7, .8]]])
                + (1 if enabled else 0),
                pred_logits=torch.tensor([[[9., 2.], [1., 8.]]])
                + (100 if enabled else 0))


class ToyFrontend(nn.Module):
    def __init__(self, change=None):
        super().__init__()
        self.content_enabled = False
        self.change = change

    def forward(self, samples):
        output = dict(pool=dict(ids=torch.tensor([[9, 3, 8]]),
                                selected_local=torch.tensor([[2, 0]])),
                      boxes_unact=torch.zeros(1, 2, 4), enc_logits=torch.zeros(1, 3, 2))
        if not self.content_enabled:
            if self.change == 'selected_indices':
                output['pool']['selected_local'] = torch.tensor([[0, 2]])
            elif self.change:
                output[self.change] += 1
        return output


class ToyDetector(nn.Module):
    def __init__(self, change=None, fail_disabled=False):
        super().__init__()
        self.frontend = ToyFrontend(change)
        self.calls = []
        self.fail_disabled = fail_disabled

    def forward(self, samples):
        self.calls.append(self.frontend.content_enabled)
        self.frontend(samples)
        if self.fail_disabled and not self.frontend.content_enabled:
            raise RuntimeError('synthetic forward failure')
        return predictions(self.frontend.content_enabled)


class CrossAblationTests(unittest.TestCase):
    def test_cross_outputs_preserve_query_slots_and_head_sources(self):
        on, off = predictions(True), predictions(False)
        for mode, boxes_on, scores_on in (
                ('on_on', True, True), ('off_off', False, False),
                ('on_boxes_off_scores', True, False), ('off_boxes_on_scores', False, True)):
            with self.subTest(mode=mode):
                output = runner().mix_outputs(on, off, mode)
                torch.testing.assert_close(output['pred_boxes'], (on if boxes_on else off)['pred_boxes'])
                torch.testing.assert_close(output['pred_logits'], (on if scores_on else off)['pred_logits'])

    def test_wrapper_restores_content_switch_and_audits_each_cross_pair(self):
        detector = ToyDetector()
        wrapper = runner().CrossContentModel(detector)
        for initial in (False, True):
            for mode in ('on_on', 'off_off', 'on_boxes_off_scores', 'off_boxes_on_scores'):
                with self.subTest(initial=initial, mode=mode):
                    detector.frontend.content_enabled = initial
                    detector.calls = []
                    wrapper.set_mode(mode)
                    output = wrapper(torch.zeros(1))
                    expected = runner().mix_outputs(predictions(True), predictions(False), mode)
                    for key in expected:
                        torch.testing.assert_close(output[key], expected[key])
                    self.assertEqual(detector.frontend.content_enabled, initial)
                    cross = mode not in ('on_on', 'off_off')
                    self.assertEqual(detector.calls, [True, False] if cross else [mode == 'on_on'])
                    self.assertEqual(wrapper.audit_result()['paired_batches'], int(cross))
                    self.assertTrue(wrapper.audit_result()['passed'])
                    self.assertFalse(detector.frontend._forward_hooks)

    def test_frontend_differences_are_recorded_without_stopping_the_forward(self):
        for change in ('selected_indices', 'boxes_unact', 'enc_logits'):
            with self.subTest(change=change):
                wrapper = runner().CrossContentModel(ToyDetector(change))
                wrapper.set_mode('on_boxes_off_scores')
                output = wrapper(torch.zeros(1))
                self.assertIn('pred_boxes', output)
                audit = wrapper.audit_result()
                self.assertFalse(audit['passed'])
                self.assertEqual(audit['mismatched_batches'][change], 1)

    def test_forward_error_restores_switch_and_removes_hook(self):
        detector = ToyDetector(fail_disabled=True)
        detector.frontend.content_enabled = True
        wrapper = runner().CrossContentModel(detector)
        wrapper.set_mode('off_boxes_on_scores')
        with self.assertRaisesRegex(RuntimeError, 'synthetic'):
            wrapper(torch.zeros(1))
        self.assertTrue(detector.frontend.content_enabled)
        self.assertFalse(detector.frontend._forward_hooks)


if __name__ == '__main__':
    unittest.main()
