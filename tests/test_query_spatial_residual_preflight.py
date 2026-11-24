"""Check the staged residual gradient requirements without a GPU dataset."""
import importlib
from pathlib import Path
import unittest

import torch


class SpatialResidualPreflightTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(Path('tools/preflight_query_spatial_residual.py').is_file(),
                        'Spatial residual preflight is not implemented')
        self.module = importlib.import_module('tools.preflight_query_spatial_residual')

    def test_zero_input_gradient_is_allowed_only_on_the_first_step(self):
        check = self.module.validate_residual_gradients
        check(torch.ones(2, 3), torch.zeros(1, 3), step=0)
        with self.assertRaisesRegex(AssertionError, 'did not open'):
            check(torch.ones(2, 3), torch.zeros(1, 3), step=1)
        check(torch.ones(2, 3), torch.ones(1, 3), step=1)

    def test_invalid_localization_projection_or_input_gradient_is_rejected(self):
        check = self.module.validate_residual_gradients
        for value in (0., float('nan'), float('inf')):
            with self.subTest(projection_gradient=value):
                with self.assertRaisesRegex(AssertionError, 'new-projection gradient'):
                    check(torch.full((2, 3), value), torch.zeros(1, 3), step=0)
        for value in (float('nan'), float('inf')):
            with self.subTest(input_gradient=value):
                with self.assertRaisesRegex(AssertionError, 'Nonfinite residual input gradient'):
                    check(torch.ones(2, 3), torch.full((1, 3), value), step=0)


if __name__ == '__main__':
    unittest.main()
