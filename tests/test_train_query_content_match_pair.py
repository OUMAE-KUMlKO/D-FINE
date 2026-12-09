import importlib
import unittest

import torch
from torch import nn


class RunnerTests(unittest.TestCase):
    def test_initial_signature_compares_only_shared_receiver_gradients(self):
        name = 'tools.train_query_content_match_pair'
        self.assertIsNotNone(importlib.util.find_spec(name), 'paired runner is not implemented')
        runner = importlib.import_module(name)
        common = nn.Parameter(torch.ones(2))
        extra = nn.Parameter(torch.ones(2))
        common.grad = torch.tensor([1., 2.])
        extra.grad = torch.tensor([3., 4.])
        receiver_key = runner.DECODER_PREFIX + 'gateway.gate.weight'
        head_key = runner.HEAD_PREFIX + 'bilinear'
        pred = dict(pred_logits=torch.ones(1), pred_boxes=torch.ones(1))
        losses = dict(loss_bbox=torch.ones(1))
        control = runner.signature(pred, losses, {receiver_key: common})
        content = runner.signature(pred, losses, {receiver_key: common, head_key: extra})
        self.assertEqual(set(content['decoder_gradients']), {receiver_key})
        self.assertEqual(runner.compare_initial_signatures(control, content),
                         dict(predictions=0., losses=0., decoder_gradients=0.))


if __name__ == '__main__':
    unittest.main()
