import random
import unittest

import numpy as np
import torch

import tools.probe_pre_reference_grad as probe
from tools.probe_pre_reference_grad import assert_same, rng_state, restore_rng, snapshot


class ReferenceProbeTests(unittest.TestCase):
    def test_cli_defaults_to_all_and_final_only_selects_no_auxiliary_gradient(self):
        command = ['--config','config.yml','--checkpoint','source.pth','--output','probe.json']
        self.assertEqual(probe.parse_args(command).objective,'all')
        args = probe.parse_args(command+['--objective','final_boxes'])
        final,aux = torch.tensor(2.,requires_grad=True),torch.tensor(3.,requires_grad=True)
        losses = dict(loss_bbox=5*final.square(),loss_giou=2*final,loss_bbox_pre=aux.square())
        selected = probe.training_objective(losses,args.objective)
        gradients = torch.autograd.grad(selected,(final,aux),allow_unused=True)
        self.assertEqual(selected.item(),24.)
        self.assertEqual(gradients[0].item(),22.)
        self.assertIsNone(gradients[1])

    def test_snapshot_detects_nested_prediction_and_match_changes(self):
        original = {'pred_boxes': torch.tensor([.2]), 'matches': [(torch.tensor([1]), torch.tensor([2]))]}
        saved = snapshot(original)
        assert_same(saved, original)
        original['matches'][0][0][0] = 0
        with self.assertRaises(AssertionError):
            assert_same(saved, original)
        self.assertEqual(saved['matches'][0][0].item(), 1)

    def test_rng_replay_includes_all_cpu_sources(self):
        state = rng_state()
        first = (random.random(), np.random.rand(), torch.rand(3))
        restore_rng(state)
        second = (random.random(), np.random.rand(), torch.rand(3))
        assert_same(snapshot(first), second)


if __name__ == '__main__':
    unittest.main()
