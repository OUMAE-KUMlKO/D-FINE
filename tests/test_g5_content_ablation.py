"""Focused CPU checks for the two content ablations of shared wide G5."""
import copy
import importlib
import importlib.util
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from tools.query_boundary_content_live import BoundaryContentBridge


class Evidence(nn.Module):
    def forward(self, evidence):
        return {'pool': {'selected_boundary_evidence': evidence}}


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.frontend = Evidence()
        self.first_sampling_head = nn.Linear(256, 256, bias=False)
        self.layer = nn.Identity()
        self.boundary_content = BoundaryContentBridge()
        self.frontend.register_forward_hook(self.boundary_content.capture_evidence)
        self.layer.register_forward_hook(self.boundary_content.reconstruct)

    def forward(self, q, content, evidence):
        self.frontend(evidence)
        self.boundary_content._capture.scale_content = content
        return self.layer(q + self.first_sampling_head(q))


class ContentAblationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.assertIsNotNone(importlib.util.find_spec('tools.g5_content_ablation'),
                             'G5 content ablation adapter is missing')
        self.adapter = importlib.import_module('tools.g5_content_ablation')

    def inputs(self):
        return (torch.randn(1, 303, 256, requires_grad=True),
                torch.randn(1, 303, 3, 256, requires_grad=True),
                torch.randn(1, 300, 4, 3, 32, requires_grad=True))

    def model(self, mode):
        model = Detector()
        before = {key: value.clone() for key, value in model.state_dict().items()}
        self.adapter.configure_content_ablation(model, mode)
        self.assertEqual(before.keys(), model.state_dict().keys())
        for key, value in before.items():
            self.assertTrue(torch.equal(value, model.state_dict()[key]), key)
        self.assertEqual(sum(p.numel() for p in model.boundary_content.head.parameters()), 75936)
        return model

    def nonzero_head(self, model):
        with torch.no_grad():
            for output in model.boundary_content.head.content_out:
                output.weight.normal_(std=.03)

    def test_sampling_only_identity_frozen_and_optimizer_excludes_content(self):
        model = self.model('sampling_only')
        self.nonzero_head(model)
        q, content, evidence = self.inputs()
        head = model.boundary_content.head
        ordinary = q[:, -300:]
        self.assertIs(head(ordinary, content[:, -300:], evidence.flatten(2)), ordinary)
        expected = q + model.first_sampling_head(q)
        result = model(q, content, evidence)
        self.assertTrue(torch.equal(result, expected))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.5e-4)
        from tools.train_query_full80 import validate_optimizer
        validate_optimizer(model, optimizer)
        assigned = {id(p) for group in optimizer.param_groups for p in group['params']}
        self.assertTrue(all(not p.requires_grad and id(p) not in assigned for p in head.parameters()))
        result.square().mean().backward()
        self.assertTrue(all(p.grad is None for p in head.parameters()))
        self.assertGreater(float(model.first_sampling_head.weight.grad.norm()), 0)
        self.assertIsNone(evidence.grad)
        self.assertTrue(model.boundary_content.last_stats['dn_exact'])

    def test_no_boundary_ignores_real_evidence_but_content_and_bias_remain_live(self):
        model = self.model('no_boundary')
        self.nonzero_head(model)
        q, content, evidence = self.inputs()
        result = model(q, content, evidence)
        changed_evidence = model(q, content, evidence + torch.randn_like(evidence) * 10)
        self.assertTrue(torch.equal(result, changed_evidence))
        changed_content = model(q, content + torch.randn_like(content), evidence)
        self.assertGreater(float((result - changed_content).abs().max()), 0)
        self.assertTrue(torch.equal(result[:, :3], changed_content[:, :3]))
        result.square().mean().backward()
        head = model.boundary_content.head
        self.assertIsNone(evidence.grad)
        self.assertGreater(float(content.grad.norm()), 0)
        self.assertEqual(float(head.evidence_condition.weight.grad.norm()), 0)
        self.assertGreater(float(head.evidence_condition.bias.grad.norm()), 0)
        self.assertTrue(all(p.requires_grad for p in head.parameters()))
        optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-4)
        from tools.train_query_full80 import validate_optimizer
        validate_optimizer(model, optimizer)

    def test_ema_copy_keeps_own_hooks_head_mode_and_parameters(self):
        for mode in self.adapter.CONTENT_ABLATIONS:
            model = self.model(mode)
            inputs = self.inputs()
            model(*inputs)
            ema = copy.deepcopy(model)
            bridge = ema.boundary_content
            self.assertEqual(bridge.head.content_ablation, mode)
            self.assertIsNot(bridge, model.boundary_content)
            self.assertTrue(all(hook.__self__ is bridge for hook in ema.frontend._forward_hooks.values()))
            self.assertTrue(all(hook.__self__ is bridge for hook in ema.layer._forward_hooks.values()))
            for first, second in zip(model.parameters(), ema.parameters()):
                self.assertNotEqual(first.data_ptr(), second.data_ptr())
            self.assertTrue(torch.equal(model(*inputs), ema(*inputs)))
            model.boundary_content.enabled = False
            self.assertTrue(bridge.enabled)
            self.assertIsNone(bridge._evidence)
            self.assertIsNone(bridge._capture.scale_content)

    def test_preflight_gate_rejects_mode_mismatch_incomplete_or_duplicate_ranks(self):
        entry = importlib.import_module('tools.train_g5_content_ablation_full120')
        for mode in self.adapter.CONTENT_ABLATIONS:
            steps = [dict(step=i, input_image_size=[resolution, resolution])
                     for i, resolution in enumerate((800, 640, 800), 1)]
            report = dict(passed=True, wide_evidence_passed=True, content_ablation=mode,
                protocol=entry.training_protocol(mode), ranks=[dict(passed=True, rank=i,
                    content_ablation=mode, steps=steps) for i in range(8)])
            entry.validate_preflight_report(report, mode)
            wrong_mode = copy.deepcopy(report)
            wrong_mode['ranks'][0]['content_ablation'] = 'no_boundary' if mode == 'sampling_only' else 'sampling_only'
            missing = copy.deepcopy(report)
            missing['ranks'][0]['steps'] = steps[:2]
            duplicate = copy.deepcopy(report)
            duplicate['ranks'][0]['rank'] = 1
            for invalid in (wrong_mode, missing, duplicate):
                with self.assertRaises(RuntimeError):
                    entry.validate_preflight_report(invalid, mode)

    def test_preflight_observer_keeps_final_only_sampler_route_in_both_modes(self):
        from tools.final_only_sampling_gradient import FinalOnlySamplingGradient
        from tools.train_g5_content_ablation_full120 import ContentAblationFull120Solver
        for mode in self.adapter.CONTENT_ABLATIONS:
            model = self.model(mode)
            inputs = self.inputs()
            result = model(*inputs)
            losses = dict(loss_bbox=result.square().mean(), loss_giou=result.abs().mean(),
                          loss_aux=result.sin().mean())
            final = losses['loss_bbox'] + losses['loss_giou']
            full = sum(losses.values())
            sampler = model.first_sampling_head.weight
            expected_sampler, = torch.autograd.grad(final * 16., sampler, retain_graph=True)
            expected_q, = torch.autograd.grad(full * 16., inputs[0], retain_graph=True)
            solver = ContentAblationFull120Solver.__new__(ContentAblationFull120Solver)
            solver.cfg = SimpleNamespace(yaml_cfg={'g5_content_ablation': mode})
            solver.model = model
            solver.scaler = SimpleNamespace(get_scale=lambda: 16.)
            solver.preflight_observe_content = True
            with FinalOnlySamplingGradient(sampler) as route:
                solver.sampling_route = route
                solver.prepare_sampling_gradient(None, None, losses)
                (full * 16.).backward()
                self.assertEqual(route.replacements, 1)
            torch.testing.assert_close(sampler.grad, expected_sampler, rtol=0, atol=0)
            torch.testing.assert_close(inputs[0].grad, expected_q, rtol=0, atol=0)
            if mode == 'sampling_only':
                self.assertEqual(solver.preflight_content_localization_norm, 0)
            else:
                self.assertGreater(solver.preflight_content_localization_norm, 0)


if __name__ == '__main__':
    unittest.main()
