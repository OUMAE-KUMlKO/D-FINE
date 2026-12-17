import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector


class TangentStructureTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.model = TinyPoolDetector().requires_grad_(False)
        self.model.decoder = nn.Module()
        self.model.decoder.enc_score_head = self.model.score

    def test_zero_identity_original_return_formats_and_no_extra_sampling(self):
        from tools.c_tangent_structure import TangentStructureContext, TangentStructureResidual
        self.assertEqual(sum(p.numel() for p in TangentStructureResidual().parameters()), 36896)
        head = TangentStructureResidual(evidence_dim=4)
        for export_spatial in (False, True):
            self.model.frontend.export_boundary_spatial = export_spatial
            original = self.model()
            original_pool = self.model.last_pool
            with TangentStructureContext(self.model, head) as context:
                with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                    current = self.model()
                    self.assertEqual(sampling.call_count, 1)
                self.assertEqual(context.structured_calls, 1)
                for key in ('pred_logits', 'pred_boxes'):
                    self.assertTrue(torch.equal(original[key], current[key]), key)
                for key, value in original_pool.items():
                    self.assertTrue(torch.equal(value, context.pool[key]), key)
                samples, valid = context.inputs()
                self.assertEqual(samples.shape, (1, 400, 4, 3, 3, 4))
                self.assertEqual(valid.shape, (1, 400, 4, 3, 3))
                self.assertFalse(samples.requires_grad)
                context.enabled = False
                with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                    restored = self.model()
                    self.assertEqual(sampling.call_count, 1)
                self.assertTrue(torch.equal(original['pred_logits'], restored['pred_logits']))
            self.assertNotIn('_structured_boundary_evidence', vars(self.model.frontend))
            self.assertEqual(len(self.model.frontend._forward_pre_hooks), 0)
            self.assertEqual(len(self.model.frontend.boundary_encoder._forward_hooks), 0)

    def test_pooled_masks_match_native_valid_mean_including_all_invalid(self):
        from tools.c_tangent_structure import TangentStructureResidual
        head = TangentStructureResidual(pooled=True, evidence_dim=1, normal=1)
        with torch.no_grad():
            head.readout.weight.fill_(1.)
        inputs = []
        handle = head.readout.register_forward_pre_hook(lambda _module, args: inputs.append(args[0]))
        samples = torch.tensor([1., 9., 3.]).reshape(1, 1, 1, 3, 1, 1).expand(1, 1, 4, 3, 1, 1)
        valid = torch.ones(samples.shape[:-1], dtype=torch.bool)
        head(samples, valid)
        torch.testing.assert_close(inputs[-1], torch.full((1, 1, 12), 13. / 3))
        valid[..., 1, :] = False
        self.assertEqual(float(head(samples, valid)), 16.)
        expected = torch.tensor([2., 0., 2.]).repeat(4).reshape(1, 1, 12)
        self.assertTrue(torch.equal(inputs[-1], expected))
        self.assertEqual(float(head(samples, torch.zeros_like(valid))), 0.)
        self.assertTrue(torch.equal(inputs[-1], torch.zeros_like(inputs[-1])))
        handle.remove()

    def test_tangent_exchange_keeps_pooled_input_but_changes_structured_response(self):
        from tools.c_tangent_structure import TangentStructureResidual
        structured = TangentStructureResidual(evidence_dim=1, normal=1)
        pooled = TangentStructureResidual(pooled=True, evidence_dim=1, normal=1)
        with torch.no_grad():
            structured.readout.weight[0, 0] = 1.
        pooled.load_state_dict(structured.state_dict(), strict=True)
        samples = torch.tensor([1., 9., 3.]).reshape(1, 1, 1, 3, 1, 1).expand(1, 1, 4, 3, 1, 1)
        swapped = samples.flip(3)
        valid = torch.ones(samples.shape[:-1], dtype=torch.bool)
        observed = []
        handle = pooled.readout.register_forward_pre_hook(lambda _module, args: observed.append(args[0]))
        first, second = pooled(samples, valid), pooled(swapped, valid)
        handle.remove()
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(observed[0], observed[1]))
        self.assertEqual(float(structured(samples, valid)), 1.)
        self.assertEqual(float(structured(swapped, valid)), 3.)
        valid[..., 0, :] = False
        self.assertEqual(float(structured(samples, valid)), 0.)

    def test_recomputed_scores_gradient_isolation_and_independent_context_cleanup(self):
        from tools.c_tangent_structure import TangentStructureContext, TangentStructureResidual
        other = copy.deepcopy(self.model)
        structured = TangentStructureResidual(evidence_dim=4)
        pooled = TangentStructureResidual(pooled=True, evidence_dim=4)
        pooled.load_state_dict(structured.state_dict(), strict=True)
        original_method = self.model.frontend._structured_boundary_evidence
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with TangentStructureContext(self.model, structured) as first, TangentStructureContext(other, pooled) as second:
                with torch.no_grad():
                    self.model()
                    other()
                self.assertTrue(torch.equal(first.pool['logits'], second.pool['logits']))
                first_samples = first.inputs()[0]
                other()
                self.assertTrue(torch.equal(first_samples, first.inputs()[0]))
                logits = first.classify(structured(*first.inputs()))
                self.assertTrue(torch.equal(logits, first.pool['logits']))
                F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits)).backward()
                self.assertGreater(float(structured.readout.weight.grad.norm()), 0.)
                for name, parameter in self.model.named_parameters():
                    if 'tangent_structure_head' not in name:
                        self.assertIsNone(parameter.grad, name)
                with torch.no_grad():
                    structured.readout.weight.normal_(std=.1)
                    self.model()
                logits = first.classify(structured(*first.inputs()))
                self.assertTrue(torch.equal(logits, first.pool['logits']))
                first.enabled = False
                with torch.no_grad():
                    self.model()
                self.assertTrue(torch.equal(first.pool['logits'], second.pool['logits']))
                raise RuntimeError('intentional')
        self.assertEqual(self.model.frontend._structured_boundary_evidence, original_method)
        self.assertNotIn('_structured_boundary_evidence', vars(other.frontend))
        self.assertIsNone(first.pool)
        self.assertIsNone(second.pool)
        with self.assertRaisesRegex(RuntimeError, 'fresh'):
            first.inputs()


if __name__ == '__main__':
    unittest.main()
