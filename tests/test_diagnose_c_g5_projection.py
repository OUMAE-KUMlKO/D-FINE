from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn

from tools.diagnose_c_g5_projection import (
    affine_metrics, fit_ridge, read_images, reuse_c_projection, split_images, weight_affine,
)


class ProjectionDiagnosticTests(unittest.TestCase):
    def test_reads_image_metadata_without_parsing_annotations(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'train.json'
            path.write_text('{"images":[{"id":1,"file_name":"1.jpg"}],"annotations":invalid}')
            self.assertEqual(read_images(path), [{'id': 1, 'file_name': '1.jpg'}])

    def test_activation_fit_recovers_correlated_holdout_features(self):
        c = nn.Conv2d(2, 1, 1, bias=True).double()
        g5 = nn.Conv2d(2, 1, 1, bias=True).double()
        with torch.no_grad():
            c.weight.copy_(torch.tensor([[[[1.]], [[0.]]]]))
            c.bias.fill_(2.)
            g5.weight.copy_(torch.tensor([[[[0.]], [[1.]]]]))
            g5.bias.fill_(3.)
        signal = torch.arange(8, dtype=torch.float64).unsqueeze(1)
        c_values = signal + 2
        g5_values = signal * 4 + 10

        fixed = weight_affine(c, g5)
        ridge = fit_ridge(c_values[:5], g5_values[:5], 1e-4)
        fixed_report = affine_metrics(c_values[5:], g5_values[5:], fixed)
        ridge_report = affine_metrics(c_values[5:], g5_values[5:], ridge)

        torch.testing.assert_close(fixed[1], torch.tensor([3.], dtype=torch.float64))
        self.assertGreater(fixed_report['relative_l2'], .8)
        self.assertLess(ridge_report['relative_l2'], .001)
        self.assertEqual(ridge_report['mse'], ridge_report['channel_mse'][0])
        self.assertEqual(ridge_report['relative_l2'], ridge_report['channel_relative_l2'][0])

    def test_split_is_seeded_by_image_and_disjoint(self):
        images = [{'id': i, 'file_name': f'{i}.jpg'} for i in range(12)]
        partitions = split_images(images, 5, 3, seed=0)
        self.assertEqual(partitions, split_images(list(reversed(images)), 5, 3, seed=0))
        fit, holdout = partitions
        self.assertEqual((len(fit), len(holdout)), (5, 3))
        self.assertTrue({item['id'] for item in fit}.isdisjoint(item['id'] for item in holdout))

    def test_reuses_only_the_current_forward_and_restores_g5(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.frontend = nn.Module()
                self.frontend.projection = nn.Conv2d(2, 1, 1)
                self.refiner = nn.Module()
                self.refiner.heads = nn.ModuleList([nn.Module()])
                self.refiner.heads[0].projection = nn.Conv2d(2, 1, 1)

            def forward(self, x, capture=True):
                if capture:
                    self.frontend.projection(x)
                return self.refiner.heads[0].projection(x)

        model = Model().eval()
        inputs = torch.randn(2, 2, 3, 3, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            original = model(inputs)
            c_features = model.frontend.projection(inputs)
            with reuse_c_projection(model, {'weight': [[2.]], 'bias': [1.]}) as stats:
                torch.testing.assert_close(model(inputs), c_features * 2 + 1)
                with self.assertRaisesRegex(RuntimeError, 'same detector forward'):
                    model(inputs, capture=False)
                self.assertEqual(stats, {'c_projections': 1, 'g5_reconstructions': 1})
            torch.testing.assert_close(model(inputs), original)
            self.assertNotIn('forward', vars(model.refiner.heads[0].projection))


if __name__ == '__main__':
    unittest.main()
