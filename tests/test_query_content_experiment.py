"""The short probe must gate paired training on completed, comparable results."""
import unittest

import torch
from torch import nn

from tools.prepare_query_content_run import paired_decision, paired_update_check
from tools.preflight_query_content import partition_losses, probe_loss_gradients


class QueryContentExperimentTest(unittest.TestCase):
    def test_gradient_probe_supports_named_output_projection(self):
        class NamedHead(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_projection = nn.Linear(4, 2)
                self.output_projection = nn.Linear(2, 3)
                nn.init.zeros_(self.output_projection.weight)
                nn.init.zeros_(self.output_projection.bias)

            def forward(self, value):
                return self.output_projection(torch.nn.functional.gelu(self.input_projection(value)))

        model = nn.Module()
        model.frontend = nn.Module()
        model.frontend.content_head = NamedHead()
        model.frontend.scoring = nn.Linear(3, 2)

        def forward_losses():
            query = model.frontend.content_head(torch.randn(2, 4)) + 1
            return {'loss_vfl': query.square().mean(), 'loss_bbox': (query + 1).square().mean(),
                    'loss_vfl_enc_0': model.frontend.scoring(torch.randn(2, 3)).square().mean()}

        report = probe_loss_gradients(model, forward_losses)
        for part in ('classification', 'localization'):
            self.assertGreater(report[part]['output_projection.weight'], 0)
            self.assertEqual(report[part]['input_projection.weight'], 0)
        self.assertTrue(all(value is None for value in report['encoder'].values()))

    def test_each_gradient_probe_releases_its_graph_before_the_next_forward(self):
        model = nn.Module()
        model.frontend = nn.Module()
        model.frontend.content_head = nn.Sequential(nn.LayerNorm(4), nn.Linear(4, 2),
                                                    nn.GELU(), nn.Linear(2, 3))
        model.frontend.scoring = nn.Linear(3, 2)
        nn.init.zeros_(model.frontend.content_head[-1].weight)
        nn.init.zeros_(model.frontend.content_head[-1].bias)
        contexts = []
        calls = []

        class SavedTensor(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                ctx.save_for_backward(value)
                contexts.append(ctx)
                return value.clone()

            @staticmethod
            def backward(ctx, gradient):
                ctx.saved_tensors
                return gradient

        def forward_losses():
            if contexts:
                # retain_graph=True would leave these tensors accessible here.
                with self.assertRaises(RuntimeError):
                    contexts[-1].saved_tensors
            calls.append(1)
            query = SavedTensor.apply(model.frontend.content_head(torch.randn(2, 4))) + 1
            return {'loss_vfl': query.square().mean(), 'loss_bbox': (query + 1).square().mean(),
                    'loss_vfl_enc_0': model.frontend.scoring(torch.randn(2, 3)).square().mean()}

        report = probe_loss_gradients(model, forward_losses)
        self.assertEqual(len(calls), 3)
        for name in ('classification', 'localization'):
            self.assertGreater(report[name]['3.weight'], 0)
            self.assertEqual(report[name]['1.weight'], 0)
        self.assertTrue(all(value is None for value in report['encoder'].values()))
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_paired_comparison_requires_same_effective_update_budget(self):
        control = {'status': 'completed', 'completed_epochs': 4, 'optimizer_updates': 808}
        variant = dict(control)
        self.assertTrue(paired_update_check(control, variant)['comparable'])
        variant['optimizer_updates'] = 807
        self.assertFalse(paired_update_check(control, variant)['comparable'])
        variant.update(optimizer_updates=808, completed_epochs=3)
        self.assertFalse(paired_update_check(control, variant)['comparable'])

    def test_probe_requires_ap_noninferiority_and_localization_or_small_gain(self):
        initial = {'coco_eval_bbox': [.297, .498, .295, .204] + [0.] * 8}
        status = {'status': 'completed', 'optimizer_updates': 300,
                  'disabled_max_metric_deviation': 0., 'metrics': initial}
        self.assertFalse(paired_decision(initial, status)['run_paired'])
        status['metrics'] = {'coco_eval_bbox': [.298, .498, .296, .204] + [0.] * 8}
        self.assertTrue(paired_decision(initial, status)['run_paired'])
        status['metrics']['coco_eval_bbox'][0] = .296
        self.assertFalse(paired_decision(initial, status)['run_paired'])

    def test_probe_rejects_incomplete_or_nonrestoring_frozen_c(self):
        initial = {'coco_eval_bbox': [.297, .498, .295, .204] + [0.] * 8}
        status = {'status': 'training', 'optimizer_updates': 299,
                  'disabled_max_metric_deviation': 0., 'metrics': initial}
        with self.assertRaises(ValueError):
            paired_decision(initial, status)
        status.update(status='completed', optimizer_updates=300,
                      disabled_max_metric_deviation=.01)
        with self.assertRaises(ValueError):
            paired_decision(initial, status)

    def test_gradient_losses_exclude_denoising_and_encoder_from_decoder(self):
        losses = {'loss_vfl': 1., 'loss_vfl_aux_0': 2., 'loss_bbox': 3.,
                  'loss_giou_pre': 4., 'loss_fgl_aux_0': 5., 'loss_vfl_enc_0': 6.,
                  'loss_bbox_enc_0': 7., 'loss_vfl_dn_0': 80., 'loss_bbox_dn_pre': 90.}
        parts = partition_losses(losses)
        self.assertEqual(parts, {'classification': 3., 'localization': 12., 'encoder': 13.})


if __name__ == '__main__':
    unittest.main()
