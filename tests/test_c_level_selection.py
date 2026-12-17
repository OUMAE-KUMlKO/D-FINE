import unittest
import torch
from tools.c_level_selection import LevelSelection
from tools.evaluate_c_level_competition import allocate


class LevelTest(unittest.TestCase):
    def test_batched_identity_and_entrants(self):
        gen = torch.Generator().manual_seed(5)
        logits = torch.randn(5, 50, 3, generator=gen)
        base = logits + 0.2 * torch.randn(5, 50, 3, generator=gen)
        boxes = torch.rand(5, 50, 4, generator=gen) * 0.15 + 0.3
        boxes[0, :, 2:] = 0.00001
        old = logits.amax(2).argsort(dim=1, descending=True, stable=True)[:, :20]
        pool = dict(
            boxes=boxes,
            logits=logits,
            base_logits=base,
            selected_local=old,
            ids=torch.randint(6000, 8400, (5, 50), generator=gen),
            selected_boundary_evidence=torch.randn(5, 20, 4, 3, 32, generator=gen),
        )
        w = torch.randn(36, 2, generator=gen)
        b = torch.randn(2, generator=gen)
        ref = []
        for j in range(len(old)):
            p = {k: v[j] for k, v in pool.items()}
            ref.append(allocate(p, w, b, 'level'))
        ref = torch.stack(ref)
        for mode in ('level', 'hybrid', 'discount'):
            policy = LevelSelection(mode, w[:, 0], b[0]) if mode != 'discount' else LevelSelection(mode)
            new = policy(pool)
            self.assertTrue(torch.equal(new[new != old], ref[ref != old]))
            self.assertTrue(torch.equal(new[0], old[0]))
            self.assertTrue(all(len(set(x.tolist())) == len(x) for x in new))
            if mode == 'level':
                self.assertTrue(torch.equal(new, ref))
            if mode == 'discount':
                self.assertEqual(len(policy.state_dict()), 0)
        self.assertTrue((ref != old).any())

    def test_bundled_readout(self):
        level = LevelSelection.load('level')
        hybrid = LevelSelection.load('hybrid')
        self.assertEqual(level.weight.shape, (36,))
        self.assertEqual(level.weight.dtype, torch.float32)
        self.assertEqual(level.bias.shape, ())
        self.assertTrue(torch.equal(level.weight, hybrid.weight))
        self.assertTrue(torch.equal(level.bias, hybrid.bias))
        self.assertFalse(LevelSelection.load('discount').state_dict())

    def test_no_readout_for_learned_method(self):
        with self.assertRaises(ValueError):
            LevelSelection('level')


if __name__ == '__main__':
    unittest.main()
