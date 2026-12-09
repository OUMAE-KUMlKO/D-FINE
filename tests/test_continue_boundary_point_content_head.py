import copy
import importlib
import importlib.util
import unittest
from unittest import mock

import torch
from torch import nn


class HeadContinuationTests(unittest.TestCase):
    def test_restores_real_adamw_and_scaler_history_and_keeps_base_frozen(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.continue_boundary_point_content_head'),
                             'short new-head continuation is missing')
        module = importlib.import_module('tools.continue_boundary_point_content_head')
        from tools.preflight_query_boundary_point_content import set_probe_training_mode
        model = nn.Module()
        model.old = nn.Linear(2, 2)
        model.bn = nn.BatchNorm1d(2)
        model.boundary_content = nn.Module()
        model.boundary_content.point_head = nn.Linear(2, 2)
        set_probe_training_mode(model)
        head = model.boundary_content.point_head
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=1.25e-4)
        inputs = torch.ones(2, 2)
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            head(model.bn(model.old(inputs))).square().sum().backward()
            optimizer.step()
        # GradScaler's lazy state can be exercised on CPU without allocating CUDA tensors.
        with mock.patch('torch.cuda.is_available', return_value=True):
            scaler = torch.cuda.amp.GradScaler(init_scale=256.)
            restored_scaler = torch.cuda.amp.GradScaler(init_scale=256.)
        scaler_state = scaler.state_dict()
        scaler_state.update(scale=128., _growth_tracker=17)
        scaler.load_state_dict(scaler_state)
        checkpoint = dict(aggregation_order='pooled', head_state=copy.deepcopy(head.state_dict()),
            optimizer=copy.deepcopy(optimizer.state_dict()), scaler=scaler.state_dict(), total_optimizer_updates=3)
        restored_optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=1.25e-4)
        with torch.no_grad():
            for parameter in head.parameters(): parameter.zero_()
        module.restore_head_training_state(head, restored_optimizer, restored_scaler, checkpoint)
        self.assertEqual(head.aggregation_order, 'pooled')
        self.assertEqual(restored_scaler.state_dict(), scaler_state)
        for key, value in checkpoint['head_state'].items():
            self.assertTrue(torch.equal(head.state_dict()[key], value))
        for key, value in checkpoint['optimizer']['state'].items():
            for field, tensor in value.items():
                torch.testing.assert_close(restored_optimizer.state_dict()['state'][key][field], tensor, rtol=0, atol=0)
        before = copy.deepcopy(model.state_dict())
        restored_optimizer.zero_grad(set_to_none=True)
        head(model.bn(model.old(inputs))).square().sum().backward()
        restored_optimizer.step()
        self.assertEqual({int(state['step']) for state in restored_optimizer.state.values()}, {4})
        self.assertFalse(model.bn.training)
        for key, value in before.items():
            if not key.startswith('boundary_content.point_head.'):
                self.assertTrue(torch.equal(model.state_dict()[key], value))


if __name__ == '__main__':
    unittest.main()
