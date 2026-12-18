import random
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from tools.c_level_query_prior import load_query_prior
from tools.train_c_level_stage2 import (
    checkpoint_stats, regather, restore_rng, update_best, validate_progress,
)


class StageTwoTest(unittest.TestCase):
    def test_fixed_six_feature_prior(self):
        weight = load_query_prior('cpu')
        self.assertEqual(tuple(weight.shape), (6,))
        self.assertTrue(torch.isfinite(weight).all())
        self.assertAlmostEqual(float(weight[0]), 0.1823, places=4)

    def test_raw_and_ema_winners_are_separate(self):
        best = {'raw': 29.0, 'ema': 30.0}
        better = update_best(best, {'raw': [28.0], 'ema': [30.1]})
        self.assertEqual(better, dict(raw=False, ema=True))
        self.assertEqual(best, dict(raw=29.0, ema=30.1))

    def test_stage_two_counters(self):
        solver = SimpleNamespace(
            successful_updates=29079 + 404,
            ema=SimpleNamespace(updates=29088 + 404),
            lr_scheduler=SimpleNamespace(last_epoch=73),
            sampling_route=SimpleNamespace(replacements=404),
        )
        checkpoint_stats(solver, 73, 9)
        solver.sampling_route.replacements = 0
        with self.assertRaises(ValueError):
            checkpoint_stats(solver, 73, 9)


class StateTest(unittest.TestCase):
    def test_rng_replay(self):
        model = SimpleNamespace(
            device='cpu',
            train_dataloader=SimpleNamespace(generator=torch.Generator()),
            val_dataloader=SimpleNamespace(generator=torch.Generator()),
        )
        state = dict(
            rank=0,
            python=random.getstate(),
            numpy=np.random.get_state(),
            torch_cpu=torch.get_rng_state(),
            torch_cuda=None,
            train_loader_generator=model.train_dataloader.generator.get_state(),
            val_loader_generator=model.val_dataloader.generator.get_state(),
        )

        def take():
            return [
                random.random(),
                np.random.rand(),
                torch.rand(1).item(),
                torch.rand(1, generator=model.train_dataloader.generator).item(),
            ]

        trace = take()
        restore_rng(model, state, 0)
        self.assertEqual(trace, take())
        with self.assertRaises(ValueError):
            restore_rng(model, state, 1)

    def test_epoch_accounting(self):
        validate_progress(85, 85 * 404, 85 * 404 - 11, 11, 85, 85 * 404)
        with self.assertRaises(ValueError):
            validate_progress(85, 85 * 404, 85 * 404 - 11, 10, 85, 85 * 404)
        with self.assertRaises(ValueError):
            validate_progress(85, 85 * 404, 85 * 404 - 11, 11, 84, 85 * 404)


class AdaptTest(unittest.TestCase):
    def test_live_evidence_only(self):
        memory = torch.randn(2, 6, 8, requires_grad=True)
        ref = torch.randn(2, 6, 4, requires_grad=True)
        evidence = torch.randn(2, 6, 384, requires_grad=True)
        wanted = torch.tensor([[3, 1, 2], [0, 4, 1]])
        logits = torch.randn(2, 6, 10, requires_grad=True)
        out = dict(
            enc_logits=logits,
            enc_boxes=ref.sigmoid(),
            pool=dict(
                memory=memory,
                coarse_unact=ref,
                selected_boundary_evidence=evidence[:, :3].reshape(2, 3, 4, 3, 32),
            ),
        )
        new = regather(out, evidence, wanted)
        self.assertIs(new['enc_logits'], out['enc_logits'])
        self.assertIs(new['enc_boxes'], out['enc_boxes'])
        self.assertFalse(new['content'].requires_grad or new['boxes_unact'].requires_grad)
        new['pool']['selected_boundary_evidence'].sum().backward()
        got = evidence.grad.sum(-1) / 384
        self.assertTrue(torch.equal(got, torch.zeros_like(got).scatter_(1, wanted, 1.0)))
