"""Focused checks for the continuation protocol, independent of CUDA."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from tools.train_boundary_query import criterion_inputs, load_g5_checkpoint, optimizer_groups


class ToyG5(nn.Module):
    def __init__(self, frontend=False):
        super().__init__()
        self.backbone = nn.Linear(3, 3)
        self.encoder = nn.LayerNorm(3)
        self.decoder = nn.Linear(3, 3)
        self.refiner = nn.Linear(3, 3)
        if frontend:
            self.frontend = nn.Linear(3, 2)


class TrainingContractTests(unittest.TestCase):
    def test_checkpoint_requires_every_original_tensor(self):
        base, new = ToyG5(), ToyG5(True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.pth'
            state = base.state_dict()
            torch.save({'ema': {'module': state}}, path)
            result = load_g5_checkpoint(new, path)
            self.assertEqual(set(result['initialized_new_keys']), {'frontend.weight', 'frontend.bias'})
            for key, value in state.items():
                torch.testing.assert_close(new.state_dict()[key], value, rtol=0, atol=0)
            del state['refiner.weight']
            torch.save({'ema': {'module': state}}, path)
            with self.assertRaises(ValueError):
                load_g5_checkpoint(new, path)

    def test_optimizer_covers_g5_and_new_parameters_once(self):
        model = ToyG5(True)
        model.backbone.bias.requires_grad_(False)
        groups = optimizer_groups(model)
        parameters = [parameter for group in groups for parameter in group['params']]
        self.assertEqual(len(parameters), len({id(p) for p in parameters}))
        self.assertEqual({id(p) for p in parameters}, {id(p) for p in model.parameters() if p.requires_grad})
        lr = {id(p): group['lr'] for group in groups for p in group['params']}
        decay = {id(p): group['weight_decay'] for group in groups for p in group['params']}
        self.assertEqual(lr[id(model.backbone.weight)], 1e-5)
        self.assertEqual(lr[id(model.refiner.weight)], 2.5e-5)
        self.assertEqual(lr[id(model.frontend.weight)], 1e-3)
        self.assertEqual(decay[id(model.encoder.weight)], 0)

    def test_loss_cast_preserves_graph_and_integer_indices(self):
        leaf = torch.ones(2, dtype=torch.float16, requires_grad=True)
        indices = torch.tensor([0, 1])
        result = criterion_inputs({'aux': [{'values': leaf}], 'indices': indices})
        self.assertEqual(result['aux'][0]['values'].dtype, torch.float32)
        self.assertIs(result['indices'], indices)
        result['aux'][0]['values'].sum().backward()
        torch.testing.assert_close(leaf.grad, torch.ones_like(leaf))


if __name__ == '__main__':
    unittest.main()
