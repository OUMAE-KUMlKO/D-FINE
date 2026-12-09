"""CPU integration checks for the tangent-only sampling preflight."""
import unittest

import torch
from torch import nn

from tools import probe_tangent_sampling as probe


class TangentSamplingProbeTests(unittest.TestCase):
    def test_real_model_zero_identity_then_tangent_only_intervention(self):
        from tests.test_boundary_first_sampling import Pyramid
        from src.zoo.dfine.boundary_score import DFINEBoundaryScore
        from src.zoo.dfine.dfine_decoder import DFINETransformer

        torch.manual_seed(43)
        decoder = DFINETransformer(num_classes=4, hidden_dim=16, num_queries=300, feat_channels=[16] * 3,
            feat_strides=[8, 16, 32], num_levels=3, num_layers=6, nhead=8, num_points=[3, 6, 3],
            dim_feedforward=32, num_denoising=4)
        model = DFINEBoundaryScore(nn.Identity(), Pyramid(), decoder, hidden_dim=8, query_pool_size=360,
            query_evidence_dim=32, checkpoint_strips=False, first_sampling=True,
            first_sampling_tangent_detail=True)
        with torch.no_grad():
            model.first_sampling_head.projection.weight.normal_(std=.01)
            model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in model.decoder.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
        samples = torch.randn(1, 16, 160, 192)
        flags = [parameter.requires_grad for parameter in model.parameters()]
        modes = [module.training for module in model.modules()]
        identity = probe.check_initial_identity(model, samples)
        self.assertTrue(identity['passed'])
        self.assertTrue(identity['all_six_layers_exact'])
        self.assertTrue(identity['frontend_pool_exact'])
        self.assertGreater(identity['original_sampling_max_abs_pixels'], 0.)
        self.assertEqual(flags, [parameter.requires_grad for parameter in model.parameters()])
        self.assertEqual(modes, [module.training for module in model.modules()])
        self.assertTrue(model.first_sampling_head.tangent_enabled)
        frozen = {key: value.detach().clone() for key, value in model.state_dict().items()
                  if key != 'first_sampling_head.tangent_projection.weight'}
        with torch.no_grad():
            model.first_sampling_head.tangent_projection.weight.normal_(std=.01)
        result = probe.check_trained_intervention(model, samples)
        self.assertTrue(result['passed'])
        self.assertTrue(result['checks']['attention_weights_equal'])
        self.assertTrue(result['checks']['other_levels_locations_equal'])
        self.assertGreater(result['max_sampling_difference_pixels'], 0.)
        self.assertTrue(all(torch.equal(model.state_dict()[key], value) for key, value in frozen.items()))
        self.assertEqual(flags, [parameter.requires_grad for parameter in model.parameters()])
        self.assertEqual(modes, [module.training for module in model.modules()])


if __name__ == '__main__':
    unittest.main()
