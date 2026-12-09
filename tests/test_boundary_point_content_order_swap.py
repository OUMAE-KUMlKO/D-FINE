import copy
import importlib
import importlib.util
import unittest
from unittest import mock

import torch


class OrderSwapTests(unittest.TestCase):
    def test_response_hook_restores_order_and_preserves_actual_output_and_state(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.evaluate_boundary_point_content_order_swap'),
                             'fixed-weight order-swap evaluation is missing')
        module = importlib.import_module('tools.evaluate_boundary_point_content_order_swap')
        from tools.query_boundary_point_content import BoundaryPointContentReconstruction
        torch.manual_seed(4)
        head = BoundaryPointContentReconstruction()
        head.aggregation_order = 'pooled'
        with torch.no_grad(): head.content_out.normal_(std=.02)
        inputs = (torch.randn(1, 3, 256), torch.randn(1, 3, 8, 12, 32),
                  torch.randn(1, 3, 8, 12).softmax(-1), torch.randn(1, 3, 384))
        state = copy.deepcopy(head.state_dict())
        with torch.no_grad(): expected = head(*inputs)
        observer = module.FirstBatchOrderResponse('point')
        handle = head.register_forward_hook(observer)
        with torch.no_grad(): actual = head(*inputs)
        handle.remove()
        self.assertEqual(head.aggregation_order, 'pooled')
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(observer.stats['queries'], 3)
        self.assertGreater(observer.stats['difference_squared_sum'], 0)
        for key, value in state.items(): self.assertTrue(torch.equal(head.state_dict()[key], value))
        with mock.patch.object(head, 'forward', side_effect=RuntimeError('test failure')):
            with self.assertRaises(RuntimeError): module.reference_delta(head, inputs, 'point')
        self.assertEqual(head.aggregation_order, 'pooled')


if __name__ == '__main__':
    unittest.main()
