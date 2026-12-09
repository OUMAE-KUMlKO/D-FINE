import unittest

import torch

from tools.query_neighbor_intervention import build_interventions


class QueryNeighborInterventionTests(unittest.TestCase):
    def setUp(self):
        # First point lies inside both GTs: the matched target takes priority.
        points = torch.tensor([
            [0.35, 0.35], [0.6, 0.6], [0.9, 0.9],
            [0.6, 0.6], [0.7, 0.7], [0.85, 0.85],
            [0.9, 0.9], [0.2, 0.2], [-0.1, 0.5],
            [0.2, 0.2], [0.6, 0.6], [0.9, 0.9],
        ], dtype=torch.float64)
        self.locations = points[None, None, None].repeat(1, 2, 2, 1, 1)
        base = torch.tensor([
            0.1, 0.2, 0.3, 0.05, 0.15, 0.2,
            0.1, 0.3, 0.4, 0.2, 0.25, 0.5,
        ], dtype=torch.float64)
        self.weights = base[None, None, None].repeat(1, 2, 2, 1)
        self.weights[:, :, 1] *= 2
        self.boxes = torch.tensor([[[0.1, 0.1, 0.4, 0.4]] * 2], dtype=torch.float64)
        self.eligible = torch.tensor([[True, False]])
        self.gt = [torch.tensor([
            [0.1, 0.1, 0.4, 0.4], [0.3, 0.3, 0.8, 0.8],
        ], dtype=torch.float64)]

    def build(self, **kwargs):
        return build_interventions(
            self.locations, self.weights, self.boxes,
            self.eligible, self.gt, **kwargs,
        )

    def test_equal_removed_mass_for_every_head_and_level(self):
        result = self.build()
        expected = torch.tensor([
            [[[0.1, 0.1, 0.125], [0.2, 0.2, 0.25]],
             [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        ], dtype=self.weights.dtype)
        torch.testing.assert_close(result['removed_mass'], expected)
        for arm in ('neighbor', 'background'):
            removed = self.weights - result[arm]
            per_level = torch.stack([
                part.sum(-1) for part in removed.split((3, 6, 3), dim=-1)
            ], dim=-1)
            torch.testing.assert_close(per_level, expected)
            torch.testing.assert_close(
                result[arm].sum(-1), self.weights.sum(-1) - expected.sum(-1)
            )
            self.assertTrue((result[arm] >= 0).all())

    def test_removal_is_proportional_within_region(self):
        result = self.build()
        torch.testing.assert_close(
            result['neighbor'][0, 0, :, 3:5], self.weights[0, 0, :, 3:5] * 0.5
        )
        torch.testing.assert_close(
            result['background'][0, 0, :, 5:7], self.weights[0, 0, :, 5:7] * (2 / 3)
        )

    def test_target_overlap_outside_and_ineligible_weights_are_exactly_preserved(self):
        result = self.build()
        for arm in ('neighbor', 'background'):
            protected = [0, 7, 8, 9]
            self.assertTrue(torch.equal(
                result[arm][..., protected], self.weights[..., protected]
            ))
            self.assertTrue(torch.equal(result[arm][:, 1], self.weights[:, 1]))
            unchanged = ~result[arm + '_mask']
            self.assertTrue(torch.equal(result[arm][unchanged], self.weights[unchanged]))
        self.assertFalse(result['neighbor_mask'][..., 0].any())
        self.assertFalse(result['background_mask'][..., 0].any())
        self.assertFalse(result['neighbor_mask'][..., 8].any())
        self.assertFalse(result['background_mask'][..., 8].any())

    def test_missing_region_or_zero_mass_gives_exact_identity(self):
        for absent in ('neighbor', 'background', 'neighbor_mass'):
            with self.subTest(absent=absent):
                self.setUp()
                if absent == 'neighbor':
                    self.gt = [self.gt[0][:1]]
                elif absent == 'background':
                    self.gt[0][1] = torch.tensor([0.0, 0.0, 1.0, 1.0])
                else:
                    self.weights[..., [1, 3, 4, 10]] = 0
                result = self.build()
                self.assertTrue(torch.equal(result['neighbor'], self.weights))
                self.assertTrue(torch.equal(result['background'], self.weights))
                self.assertEqual(result['removed_mass'].count_nonzero().item(), 0)

    def test_strength_zero_is_exact_identity_and_one_removes_minimum_mass(self):
        zero = self.build(strength=0)
        for arm in ('neighbor', 'background'):
            self.assertTrue(torch.equal(zero[arm], self.weights))
        self.assertEqual(zero['removed_mass'].count_nonzero().item(), 0)
        full = self.build(strength=1)
        torch.testing.assert_close(full['removed_mass'], 2 * self.build()['removed_mass'])
        self.assertTrue((full['neighbor'] >= 0).all())
        self.assertTrue((full['background'] >= 0).all())

    def test_input_tensors_are_not_mutated(self):
        inputs = [self.locations, self.weights, self.boxes, self.eligible, self.gt[0]]
        before = [value.clone() for value in inputs]
        self.build()
        for actual, expected in zip(inputs, before):
            self.assertTrue(torch.equal(actual, expected))

    def test_each_image_uses_its_own_gt_and_empty_gt_is_supported(self):
        result = build_interventions(
            self.locations.repeat(2, 1, 1, 1, 1), self.weights.repeat(2, 1, 1, 1),
            self.boxes.repeat(2, 1, 1), self.eligible.repeat(2, 1),
            [self.gt[0], self.gt[0][:0]],
        )
        self.assertGreater(result['removed_mass'][0].sum().item(), 0)
        self.assertFalse(result['neighbor_mask'][1].any())
        self.assertEqual(result['removed_mass'][1].count_nonzero().item(), 0)
        self.assertTrue(torch.equal(result['neighbor'][1], self.weights[0]))
        self.assertTrue(torch.equal(result['background'][1], self.weights[0]))

    def test_device_dtype_and_no_grad_geometry_masks(self):
        self.locations.requires_grad_()
        self.boxes.requires_grad_()
        result = self.build()
        for key in ('neighbor', 'background', 'removed_mass'):
            self.assertEqual(result[key].device, self.weights.device)
            self.assertEqual(result[key].dtype, self.weights.dtype)
            self.assertFalse(result[key].requires_grad)
        for key in ('neighbor_mask', 'background_mask'):
            self.assertEqual(result[key].dtype, torch.bool)
            self.assertFalse(result[key].requires_grad)

    def test_invalid_strength_and_level_partition_are_rejected(self):
        for strength in (-0.1, 1.1, float('nan')):
            with self.subTest(strength=strength), self.assertRaises(ValueError):
                self.build(strength=strength)
        with self.assertRaises(ValueError):
            self.build(points_per_level=(3, 6, 2))


if __name__ == '__main__':
    unittest.main()
