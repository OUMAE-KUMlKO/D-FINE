import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector


class TinyFinePoolDetector(TinyPoolDetector):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.stages = nn.ModuleList([nn.Identity()])
        self.decoder = nn.Module()
        self.decoder.enc_score_head = self.score
        self.frontend.export_boundary_spatial = True

    def forward(self):
        self.backbone.stages[0](F.interpolate(self.feature, scale_factor=2, mode='nearest'))
        return super().forward()


class FineBoundaryEvidenceTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.model = TinyFinePoolDetector().requires_grad_(False)

    def test_zero_head_preserves_native_selection_and_q_evidence_and_off_sampling(self):
        from tools.c_fine_boundary_evidence import FineBoundaryContext, FineBoundaryResidual
        original = self.model()
        original_pool = self.model.last_pool
        head = FineBoundaryResidual(in_channels=16, evidence_dim=4)
        self.assertEqual(sum(p.numel() for p in FineBoundaryResidual().parameters()), 16416)
        with FineBoundaryContext(self.model, head) as context:
            self.assertIs(self.model.frontend.fine_evidence_head, head)
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                current = self.model()
                self.assertEqual(sampling.call_count, 2)
            for key in ('pred_logits', 'pred_boxes'):
                self.assertTrue(torch.equal(original[key], current[key]), key)
            for key in ('logits', 'selected_local', 'selected_boundary_evidence',
                        'selected_boundary_samples', 'selected_boundary_valid'):
                self.assertTrue(torch.equal(original_pool[key], context.pool[key]), key)
            features, grid, valid = context.inputs()
            self.assertEqual(features.shape, (1, 16, 40, 40))
            self.assertEqual(grid.shape, (1, 400, 36, 2))
            self.assertEqual(valid.shape, (1, 400, 4, 3, 3))
            self.assertFalse(any(value.requires_grad for value in (features, grid, valid)))
            context.enabled = False
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                restored = self.model()
                self.assertEqual(sampling.call_count, 1)
            self.assertTrue(torch.equal(restored['pred_logits'], original['pred_logits']))
        self.assertNotIn('_boundary_grid', vars(self.model.frontend))
        self.assertEqual(len(self.model.backbone.stages[0]._forward_hooks), 0)
        self.assertEqual(len(self.model.frontend.boundary_encoder._forward_hooks), 0)

    def test_nonzero_head_recomputes_actual_scores_and_keeps_raw_q_evidence(self):
        from tools.c_fine_boundary_evidence import FineBoundaryContext, FineBoundaryResidual
        head = FineBoundaryResidual(in_channels=16, evidence_dim=4)
        encoded_inputs = []
        handle = self.model.frontend.boundary_encoder.register_forward_pre_hook(
            lambda _module, args: encoded_inputs.append(args[0].detach()))
        with FineBoundaryContext(self.model, head) as context:
            self.model()
            native_logits = context.pool['logits'].clone()
            raw_evidence = encoded_inputs[-1].clone()
            with torch.no_grad():
                head.readout.weight.normal_(std=1.)
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                self.model()
                self.assertEqual(sampling.call_count, 2)
            self.assertTrue(torch.equal(raw_evidence, encoded_inputs[-1]))
            self.assertFalse(torch.equal(native_logits, context.pool['logits']))
            residual = head(*context.inputs())
            logits = context.classify(residual)
            torch.testing.assert_close(logits, context.pool['logits'], rtol=0, atol=0)
            selected = context.pool['selected_local']
            expected = raw_evidence.gather(1, selected[..., None].expand(-1, -1, 48))
            self.assertTrue(torch.equal(expected, context.pool['selected_boundary_evidence'].flatten(2)))
        handle.remove()

    def test_masks_and_same_weight_fine_coarse_resolution_control(self):
        from tools.c_fine_boundary_evidence import FineBoundaryResidual
        fine = FineBoundaryResidual(in_channels=1, evidence_dim=1, along=3, normal=1)
        coarse = FineBoundaryResidual(coarse=True, in_channels=1, evidence_dim=1, along=3, normal=1)
        with torch.no_grad():
            fine.projection.weight.fill_(1.)
            fine.readout.weight.fill_(1.)
            fine.readout.bias.zero_()
        coarse.load_state_dict(fine.state_dict(), strict=True)
        feature = torch.zeros(1, 1, 4, 4)
        feature[0, 0, 1, 1] = 4.
        grid = torch.full((1, 1, 12, 2), .375)
        valid = torch.ones(1, 1, 4, 3, 1, dtype=torch.bool)
        self.assertNotEqual(float(fine(feature, grid, valid)), float(coarse(feature, grid, valid)))
        self.assertEqual(float(fine(feature, grid, torch.zeros_like(valid))), 0.)
        # Duplicated equal samples have the same mean even with one valid tangent point.
        only_one = valid.clone()
        only_one[..., 1:, :] = False
        self.assertTrue(torch.equal(fine(feature, grid, valid), fine(feature, grid, only_one)))
        constant = torch.ones_like(feature)
        self.assertTrue(torch.equal(fine(constant, grid, valid), coarse(constant, grid, valid)))

    def test_two_step_gradients_reach_readout_then_projection_only(self):
        from tools.c_fine_boundary_evidence import FineBoundaryContext, FineBoundaryResidual
        head = FineBoundaryResidual(in_channels=16, evidence_dim=4)
        optimizer = torch.optim.SGD(head.parameters(), lr=.01)
        with FineBoundaryContext(self.model, head) as context:
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    self.model()
                residual = head(*context.inputs())
                logits = context.classify(residual)
                loss = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
                loss.backward()
                self.assertGreater(float(head.readout.weight.grad.norm()), 0.)
                projection_norm = float(head.projection.weight.grad.norm())
                if step == 0:
                    self.assertEqual(projection_norm, 0.)
                else:
                    self.assertGreater(projection_norm, 0.)
                for name, parameter in self.model.named_parameters():
                    if 'fine_evidence_head' not in name:
                        self.assertIsNone(parameter.grad, name)
                optimizer.step()

    def test_two_contexts_are_independent_and_close_after_exception(self):
        from tools.c_fine_boundary_evidence import FineBoundaryContext, FineBoundaryResidual
        other_model = copy.deepcopy(self.model)
        fine = FineBoundaryResidual(in_channels=16, evidence_dim=4)
        coarse = FineBoundaryResidual(coarse=True, in_channels=16, evidence_dim=4)
        coarse.load_state_dict(fine.state_dict(), strict=True)
        original_grid = self.model.frontend._boundary_grid
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with FineBoundaryContext(self.model, fine) as first, FineBoundaryContext(other_model, coarse) as second:
                self.model()
                other_model()
                self.assertTrue(torch.equal(first.pool['logits'], second.pool['logits']))
                self.assertIsNot(first.inputs()[0], second.inputs()[0])
                raise RuntimeError('intentional')
        self.assertEqual(self.model.frontend._boundary_grid, original_grid)
        self.assertNotIn('_boundary_grid', vars(other_model.frontend))


if __name__ == '__main__':
    unittest.main()
