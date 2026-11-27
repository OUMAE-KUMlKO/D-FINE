"""The fresh-detector probe checks total gradients, real updates and native warmup."""
import importlib.util
import math
from pathlib import Path
import unittest

import torch
from torch import nn


class Full80ProbeTests(unittest.TestCase):
    def probe(self):
        path = Path(__file__).resolve().parents[1] / 'tools/probe_query_full80.py'
        self.assertTrue(path.exists(), 'The full80 three-step preflight must exist')
        spec = importlib.util.spec_from_file_location('probe_query_full80_test', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_zero_bbox_localization_and_zero_query_gradient_do_not_reject_total_gradient(self):
        probe = self.probe()
        head = nn.Linear(2, 2, bias=False)
        zero_bbox = nn.Linear(2, 4, bias=False)
        nn.init.zeros_(zero_bbox.weight)
        query = nn.Parameter(torch.ones(2))
        features = head(torch.ones(1, 2))
        localization = zero_bbox(features).square().sum()
        localization_gradient, = torch.autograd.grad(localization, head.weight, retain_graph=True)
        self.assertEqual(float(localization_gradient.norm()), 0.)
        (localization + features.sum() + 0 * query.sum()).backward()
        report = probe.head_gradient_report({'value_projection.weight': head.weight,
                                             'query_projection.weight': query})
        self.assertGreater(report['total_norm'], 0.)
        self.assertEqual(report['parameter_norms']['query_projection.weight'], 0.)

    def test_head_family_rejects_zero_or_nonfinite_total_gradient(self):
        probe = self.probe()
        weight = nn.Parameter(torch.zeros(2))
        for gradient in (None, torch.zeros(2), torch.full((2,), float('nan'))):
            weight.grad = gradient
            with self.subTest(gradient=gradient), self.assertRaises(AssertionError):
                probe.head_gradient_report({'projection.weight': weight})

    def test_three_native_warmup_steps_update_weights_from_nonzero_first_lr(self):
        from src.optim.warmup import LinearWarmup

        probe = self.probe()
        weight = nn.Parameter(torch.zeros(2))
        parameters = {'projection.weight': weight}
        before = {name: value.detach().clone() for name, value in parameters.items()}
        optimizer = torch.optim.AdamW([weight], lr=2.5e-4)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[72])
        warmup = LinearWarmup(scheduler, warmup_duration=500)
        # Disabled CPU scaler preserves the same step API without allocating a GPU.
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        for step in range(3):
            self.assertEqual(probe.audit_warmup(optimizer, warmup, step), [(step + 1) * 2.5e-4 / 500])
            optimizer.zero_grad(set_to_none=True)
            scaler.scale((weight - 1).square().sum()).backward()
            scaler.unscale_(optimizer)
            report = probe.step_optimizer(optimizer, scaler, warmup)
            self.assertTrue(report['optimizer_updated'])
            self.assertTrue(report['scaler_updated'])
            self.assertEqual(report['optimizer_step'], step + 1)
        changes = probe.parameter_changes(parameters, before, require_weight_update=True)
        self.assertGreater(changes['projection.weight'], 0.)
        self.assertEqual(warmup.last_step, 3)

    def test_bias_only_change_does_not_satisfy_final_weight_update(self):
        probe = self.probe()
        parameters = {'query_projection.weight': nn.Parameter(torch.zeros(2)),
                      'semantic_bias': nn.Parameter(torch.tensor(math.log(99.)))}
        before = {name: value.detach().clone() for name, value in parameters.items()}
        with torch.no_grad():
            parameters['semantic_bias'].add_(.1)
        with self.assertRaisesRegex(AssertionError, 'weight'):
            probe.parameter_changes(parameters, before, require_weight_update=True)
        with torch.no_grad():
            parameters['query_projection.weight'].add_(.1)
        self.assertGreater(probe.parameter_changes(parameters, before, require_weight_update=True)
                           ['query_projection.weight'], 0.)

    def test_attention_initialization_requires_feature_values_and_trainable_free_bias(self):
        from src.zoo.dfine.query_attention import BoundaryAttentionQueryHead
        from types import SimpleNamespace

        probe = self.probe()
        head = BoundaryAttentionQueryHead(hidden_dim=256, evidence_dim=32, value_dim=256)
        model = SimpleNamespace(frontend=SimpleNamespace(content_head=head,
                                 content_attention_value_source='feature', content_attention_fixed_mass=None))
        report = probe.audit_initial_head(model, 'v256')
        self.assertAlmostEqual(report['semantic_bias'], math.log(99.), places=6)
        self.assertTrue(report['semantic_bias_trainable'])
        head.semantic_bias.requires_grad_(False)
        with self.assertRaises(AssertionError):
            probe.audit_initial_head(model, 'v256')


if __name__ == '__main__':
    unittest.main()
