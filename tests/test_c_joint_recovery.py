import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from tools.c_joint_recovery import Guard, check_checkpoint

class Dummy(torch.nn.Module):
    def __init__(self, failures, selection):
        super().__init__()
        self.norm = torch.nn.BatchNorm1d(2)
        self.failures = failures
        self.selection = selection
        self.draws = []

    def forward(self, x, targets=None):
        self.selection.calls += 1
        self.draws.append(torch.rand(1))
        y = self.norm(x)
        if len(self.draws) <= self.failures:
            y = y * float('nan')
        return {'pred_boxes': y, 'aux_outputs': [{'pred_logits': y}]}

class RecoveryTests(unittest.TestCase):
    def exercise(self, n):
        selection = SimpleNamespace(calls=0, count=0, members=0)
        model = Dummy(n, selection)
        with tempfile.TemporaryDirectory() as path:
            with Guard(model, selection, 60, Path(path)) as guard:
                out = model(torch.tensor([[1., 2.], [4., 0.]]))
                out['pred_boxes'].sum().backward()
            self.assertEqual(guard.retries, n)
            self.assertEqual(model.norm.num_batches_tracked.item(), 1)
            self.assertEqual(selection.calls, 1)
            self.assertTrue(torch.equal(model.draws[0], model.draws[-1]))
            self.assertTrue(torch.isfinite(model.norm.weight.grad).all())
            self.assertNotIn('forward', vars(model))

    def test_healthy(self): self.exercise(0)
    def test_single_retry(self): self.exercise(1)
    def test_persistent_error(self):
        with self.assertRaises(FloatingPointError): self.exercise(2)
    def test_wrong_checkpoint(self):
        with self.assertRaises(ValueError): check_checkpoint({'completed_epochs': 59})
