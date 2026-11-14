"""Boundary scoring preserves native query values and supervises the full pool."""

import copy
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.all_layer_strip import DFINEAllLayerStrip
from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd, DFINEBoundaryScore
from src.zoo.dfine.dfine_decoder import DFINETransformer


def gather(values, indices):
    return values.gather(1, indices[..., None].expand(-1, -1, values.shape[-1]))


class FeatureEncoder(nn.Module):
    hidden_dim = 16

    def forward(self, feature):
        return [feature]


def tiny_decoder():
    return DFINETransformer(
        num_classes=4, hidden_dim=16, num_queries=300, feat_channels=[16],
        feat_strides=[8], num_levels=1, num_layers=6, nhead=4,
        dim_feedforward=32, num_denoising=4,
    )


class BoundaryScoreModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.frontend = BoundaryScoreFrontEnd(hidden_dim=16, num_classes=4, evidence_dim=8)
        self.memory = torch.randn(1, 1280, 16, requires_grad=True)
        self.anchors = torch.randn(1, 1280, 4, requires_grad=True)
        self.feature = torch.randn(1, 16, 32, 40, requires_grad=True)
        self.bbox_head = nn.Linear(16, 4)
        self.score_head = nn.Linear(16, 4)

    def run_frontend(self, frontend=None, logits=None):
        return (frontend or self.frontend)(
            self.memory, self.score_head(self.memory) if logits is None else logits,
            self.anchors, self.feature, self.bbox_head, self.score_head, [[32, 40]],
        )

    def test_zero_initialization_preserves_native_ids_and_all_query_values(self):
        logits = self.score_head(self.memory)
        output = self.run_frontend(logits=logits)
        pool = output['pool']
        original_ids = logits.amax(-1).topk(300, dim=1).indices
        torch.testing.assert_close(pool['ids'][:, :300], original_ids)
        torch.testing.assert_close(pool['selected_local'], torch.arange(300)[None])
        torch.testing.assert_close(output['content'], gather(self.memory, original_ids), rtol=0, atol=0)
        torch.testing.assert_close(output['boxes_unact'], pool['coarse_unact'][:, :300], rtol=0, atol=0)
        torch.testing.assert_close(pool['base_logits'], gather(logits, pool['ids']), rtol=0, atol=0)
        torch.testing.assert_close(output['enc_logits'], pool['base_logits'], rtol=0, atol=0)
        torch.testing.assert_close(output['enc_boxes'], pool['boxes'], rtol=0, atol=0)
        self.assertEqual(tuple(output['enc_logits'].shape), (1, 1200, 4))
        self.assertEqual(tuple(output['enc_boxes'].shape), (1, 1200, 4))
        self.assertEqual(tuple(output['content'].shape), (1, 300, 16))
        self.assertFalse(output['content'].requires_grad)
        self.assertFalse(output['boxes_unact'].requires_grad)
        self.assertTrue(output['enc_logits'].requires_grad)
        self.assertTrue(output['enc_boxes'].requires_grad)
        self.assertEqual(int(pool['boundary_delta'].count_nonzero()), 0)
        self.assertEqual(len(pool['ids'][0].unique()), 1200)
        self.assertFalse(hasattr(self.frontend, 'last_output'))
        copy.deepcopy(self.frontend)

    def test_native_tie_order_and_parameter_free_pool_control(self):
        logits = torch.zeros(1, 1280, 4, requires_grad=True)
        expected = logits.amax(-1).topk(300, dim=1).indices
        control = BoundaryScoreFrontEnd(hidden_dim=16, num_classes=4, use_boundary_score=False)
        self.assertEqual(sum(p.numel() for p in control.parameters()), 0)
        self.assertEqual(len(control.state_dict()), 0)
        for frontend in (self.frontend, control):
            output = self.run_frontend(frontend, logits)
            pool = output['pool']
            torch.testing.assert_close(pool['ids'].gather(1, pool['selected_local']), expected)
            torch.testing.assert_close(output['content'], gather(self.memory, expected), rtol=0, atol=0)
            torch.testing.assert_close(output['enc_logits'], pool['base_logits'], rtol=0, atol=0)
            self.assertEqual(len(pool['selected_local'][0].unique()), 300)

    def test_nonzero_boundary_scores_only_change_indices(self):
        with torch.no_grad():
            self.frontend.delta_projection.weight.normal_(std=10.)
        output = self.run_frontend()
        pool, selected = output['pool'], output['pool']['selected_local']
        self.assertTrue(bool((selected >= 300).any()))
        selected_ids = pool['ids'].gather(1, selected)
        torch.testing.assert_close(output['content'], gather(self.memory, selected_ids), rtol=0, atol=0)
        torch.testing.assert_close(output['boxes_unact'], gather(pool['coarse_unact'], selected), rtol=0, atol=0)
        expected = pool['base_logits'] + F.linear(pool['boundary_delta'], self.score_head.weight, bias=None)
        torch.testing.assert_close(output['enc_logits'], expected, rtol=0, atol=0)
        self.assertFalse(output['content'].requires_grad)
        self.assertFalse(output['boxes_unact'].requires_grad)
        self.assertEqual(len(selected[0].unique()), 300)

    def test_classification_sampling_does_not_backpropagate_to_box_head(self):
        with torch.no_grad():
            self.frontend.delta_projection.weight.normal_(std=.1)
        output = self.run_frontend()
        output['pool']['coarse_unact'].retain_grad()
        output['enc_logits'].square().mean().backward()
        self.assertTrue(all(parameter.grad is None for parameter in self.bbox_head.parameters()))
        self.assertIsNone(output['pool']['coarse_unact'].grad)
        self.assertIsNone(self.anchors.grad)
        self.assertGreater(float(self.frontend.projection.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(self.feature.grad.abs().sum()), 0.)
        self.assertGreater(float(self.score_head.weight.grad.abs().sum()), 0.)

    def test_full_pool_supervision_opens_zero_projection_then_boundary_encoder(self):
        optimizer = torch.optim.SGD(self.frontend.parameters(), lr=.1)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            output = self.run_frontend()
            logits = output['enc_logits']
            logits.retain_grad()
            F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits)).backward()
            selected = torch.zeros(logits.shape[:2], dtype=torch.bool)
            selected.scatter_(1, output['pool']['selected_local'], True)
            self.assertTrue(bool((logits.grad[~selected].abs().sum(-1) > 0).all()))
            self.assertGreater(float(self.frontend.delta_projection.weight.grad.abs().sum()), 0.)
            for parameter in (self.frontend.boundary_encoder.weight, self.frontend.projection.weight):
                gradient = float(parameter.grad.abs().sum())
                self.assertGreater(gradient, 0.) if step else self.assertEqual(gradient, 0.)
            optimizer.step()

    def test_boundary_sampling_masks_outside_points_and_normalizes_tangents(self):
        frontend = BoundaryScoreFrontEnd(hidden_dim=1, num_classes=1, evidence_dim=1, normal=1)
        with torch.no_grad():
            frontend.projection.weight.fill_(1)
            frontend.projection.bias.zero_()
            frontend.boundary_encoder.weight.zero_()
            frontend.boundary_encoder.weight[0, 0] = 1
            frontend.boundary_encoder.bias.zero_()
        feature = torch.ones(1, 1, 8, 8)
        boxes = torch.tensor([[[.5, .125, .5, .5], [-.5, -.5, .1, .1]]])
        evidence = frontend._boundary_evidence(feature, boxes, (64, 64))
        torch.testing.assert_close(evidence, torch.tensor([[[1.], [0.]]]))

    def test_real_six_layer_wrapper_preserves_dn_and_publishes_pool_indices(self):
        model = DFINEBoundaryScore(
            nn.Identity(), FeatureEncoder(), tiny_decoder(), hidden_dim=8,
            query_pool_size=360, query_evidence_dim=8, checkpoint_strips=False,
        ).train()
        self.assertEqual(len(model.refiner.heads), 6)
        feature = torch.randn(1, 16, 20, 20)
        targets = [{'labels': torch.tensor([1]), 'boxes': torch.tensor([[.5, .5, .2, .2]])}]
        rng = torch.get_rng_state()
        with torch.no_grad():
            baseline = DFINEAllLayerStrip.forward(model, feature, targets)
        torch.set_rng_state(rng)
        captured = {}
        handle = model.frontend.register_forward_hook(lambda _m, _args, result: captured.update(result))
        try:
            output = model(feature, targets)
        finally:
            handle.remove()
        for key in ('pred_logits', 'pred_boxes'):
            torch.testing.assert_close(output[key], baseline[key])
        self.assertEqual(tuple(output['pred_boxes'].shape), (1, 300, 4))
        self.assertEqual(tuple(output['enc_aux_outputs'][0]['pred_logits'].shape), (1, 360, 4))
        self.assertEqual(tuple(output['enc_aux_outputs'][0]['pred_boxes'].shape), (1, 360, 4))
        torch.testing.assert_close(output['enc_meta']['selected_indices'], captured['pool']['selected_local'])
        self.assertFalse(output['enc_meta']['class_agnostic'])
        self.assertEqual(output['dn_meta']['dn_num_split'][1], 300)
        self.assertIn('dn_outputs', output)
        self.assertNotIn('query_aux_outputs', output)
        output['pred_logits'].square().mean().backward()
        self.assertTrue(all(parameter.grad is None for parameter in model.frontend.parameters()))
        model.eval()
        with torch.no_grad():
            output = model(feature)
        self.assertNotIn('query_aux_outputs', output)
        self.assertNotIn('enc_meta', output)

    def test_g5_checkpoint_keys_are_unchanged_and_new_keys_are_frontend_only(self):
        baseline = DFINEAllLayerStrip(nn.Identity(), FeatureEncoder(), tiny_decoder(), hidden_dim=8)
        for enabled in (True, False):
            model = DFINEBoundaryScore(nn.Identity(), FeatureEncoder(), tiny_decoder(), hidden_dim=8,
                                       use_boundary_score=enabled)
            missing, unexpected = model.load_state_dict(baseline.state_dict(), strict=False)
            self.assertFalse(unexpected)
            self.assertTrue(all(name.startswith('frontend.') for name in missing))
            self.assertEqual(bool(missing), enabled)
            self.assertEqual(set(model.state_dict()) - set(baseline.state_dict()), set(missing))
            self.assertFalse(any(part in name for name, _ in model.frontend.named_parameters()
                                 for part in ('exists', 'representative', 'relation', 'semantic', 'geometry')))


if __name__ == '__main__':
    unittest.main()
