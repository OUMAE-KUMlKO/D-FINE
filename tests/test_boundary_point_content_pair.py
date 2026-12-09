import importlib
import importlib.util
import unittest

import torch
from torch import nn


class PointPairTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.train_boundary_point_content_pair'),
                             'matched point/pooled short runner is missing')
        self.module = importlib.import_module('tools.train_boundary_point_content_pair')

    def test_pair_has_identical_independent_state_and_only_new_heads_trainable(self):
        source = nn.Module()
        source.old = nn.Linear(2, 2)
        source.bn = nn.BatchNorm1d(2)
        source.boundary_content = nn.Module()
        source.boundary_content.head = nn.Linear(2, 2)
        source.boundary_content.point_head = nn.Module()
        source.boundary_content.point_head.content_in = nn.Parameter(torch.randn(2, 2))
        source.boundary_content.point_head.content_out = nn.Parameter(torch.zeros(2, 2))
        models = self.module.make_paired_models(source)
        for name, model in models.items():
            self.assertEqual(model.boundary_content.point_head.aggregation_order, name)
            self.assertFalse(model.bn.training)
            for key, parameter in model.named_parameters():
                self.assertEqual(parameter.requires_grad, key.startswith('boundary_content.point_head.'))
        for key, value in models['point'].state_dict().items():
            other = models['pooled'].state_dict()[key]
            self.assertTrue(torch.equal(value, other))
            self.assertNotEqual(value.data_ptr(), other.data_ptr())

    def test_rng_restore_replays_random_labels_and_dropout_without_advancing_twice(self):
        torch.manual_seed(17)
        initial = self.module.capture_torch_rng()
        first_labels = torch.randint(0, 10, (128,))
        first_output = nn.functional.dropout(torch.ones(128), p=.5, training=True)
        first_after = self.module.capture_torch_rng()
        self.module.restore_torch_rng(initial)
        second_labels = torch.randint(0, 10, (128,))
        second_output = nn.functional.dropout(torch.ones(128), p=.5, training=True)
        second_after = self.module.capture_torch_rng()
        self.assertTrue(torch.equal(first_labels, second_labels))
        self.assertTrue(torch.equal(first_output, second_output))
        self.assertTrue(self.module.same_torch_rng(first_after, second_after))


if __name__ == '__main__':
    unittest.main()
