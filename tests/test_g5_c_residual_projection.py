import unittest

import torch
from torch import nn

from tools import g5_c_residual_projection as residual


class ProjectionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_level = 0
        self.frontend = nn.Module()
        self.frontend.projection = nn.Conv2d(256, 32, 1)
        self.refiner = nn.Module()
        self.refiner.heads = nn.ModuleList([nn.Module()])
        self.refiner.heads[0].projection = nn.Conv2d(256, 64, 1)

    def forward(self, feature, omit_c=False, fail_after_c=False):
        if not omit_c:
            c_feature = self.frontend.projection(feature)
        if fail_after_c:
            raise RuntimeError('test failure after C')
        g5_feature = self.refiner.heads[0].projection(feature)
        return c_feature, g5_feature


class CResidualProjectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = ProjectionModel().eval().requires_grad_(False)
        self.affine = {'weight': torch.randn(64, 32) / 4, 'bias': torch.randn(64)}
        self.basis = torch.linalg.qr(torch.randn(64, 16, dtype=torch.float64)).Q
        self.mean = torch.randn(64) / 10
        self.feature = torch.randn(2, 256, 3, 4)
        self.projection = self.model.refiner.heads[0].projection

    def test_context_matches_the_pca_correction_and_restores_methods(self):
        before = {name: value.clone() for name, value in self.model.state_dict().items()}
        with torch.no_grad():
            original_c, original_g5 = self.model(self.feature)
            ridge = torch.einsum('oc,bchw->bohw', self.affine['weight'], original_c) + self.affine['bias'][None, :, None, None]
            error = original_g5 - ridge - self.mean[None, :, None, None]
            directions = self.basis.float()
            expected = (ridge + self.mean[None, :, None, None]
                        + torch.einsum('ok,ck,bchw->bohw', directions, directions, error))
            with residual.reuse_c_residual_projection(self.model, self.affine, self.basis, self.mean) as counts:
                actual_c, actual_g5 = self.model(self.feature)
                self.assertTrue(torch.equal(actual_c, original_c))
                torch.testing.assert_close(actual_g5, expected, atol=6e-6, rtol=2e-5)
                self.assertEqual(counts, dict(forwards=1, c_projections=1,
                                              supplemental_projections=1, g5_reconstructions=1))
            self.assertNotIn('forward', vars(self.projection))
            restored_c, restored_g5 = self.model(self.feature)
            self.assertTrue(torch.equal(restored_c, original_c))
            self.assertTrue(torch.equal(restored_g5, original_g5))
            self.assertTrue(all(torch.equal(before[name], value) for name, value in self.model.state_dict().items()))

    def test_only_gradient_free_same_frame_projection_is_allowed(self):
        with residual.reuse_c_residual_projection(self.model, self.affine, self.basis, self.mean):
            with self.assertRaisesRegex(RuntimeError, 'disabled gradients'):
                self.model(self.feature)
            with torch.no_grad(), self.assertRaisesRegex(RuntimeError, 'test failure after C'):
                self.model(self.feature, fail_after_c=True)
            with torch.no_grad(), self.assertRaisesRegex(RuntimeError, 'same detector forward'):
                self.model(self.feature, omit_c=True)
            with torch.inference_mode():
                self.model(self.feature)

    def test_validates_orthonormal_fixed_rank_basis(self):
        with self.assertRaisesRegex(ValueError, 'orthonormal'):
            with residual.reuse_c_residual_projection(self.model, self.affine, self.basis * 2, self.mean):
                self.fail('Malformed basis was installed')


if __name__ == '__main__':
    unittest.main()
