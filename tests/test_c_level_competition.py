import unittest
import torch
from tools.evaluate_c_level_competition import decide, feature_level


class GroupTest(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(
            feature_level(torch.tensor([0, 6399, 6400, 7999, 8000, 8399])).tolist(), [0, 0, 1, 1, 2, 2]
        )

    def test_scope(self):
        risk = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        boss = torch.tensor([0, 0, 1, 1, 2, 2])
        levels = torch.tensor([0, 0, 1, 1, 0, 1])
        boss_levels = torch.tensor([0, 0, 0, 0, 1, 1])
        for mode, wanted in [('static', [0, 1]), ('group', [0, 1]), ('level', [2, 3]), ('image', [2, 3])]:
            self.assertEqual(decide(risk, boss, levels, boss_levels, 2, mode).tolist(), wanted)
        risk[4] = 0.21
        self.assertEqual(decide(risk, boss, levels, boss_levels, 2, 'image').tolist(), [4, 2])
        self.assertEqual(decide(risk, boss, levels, boss_levels, 2, 'level').tolist(), [2, 3])

    def test_empty_and_order(self):
        v = torch.tensor([], dtype=torch.long)
        self.assertEqual(decide(v.float(), v, v, v, 0, 'group').numel(), 0)
        boss = torch.tensor([0, 0, 1, 1])
        index = decide(
            torch.tensor([0.1, 0.5, 0.2, 0.9]), boss, torch.tensor([0, 2, 0, 0]), boss * 0, 2, 'group'
        )
        self.assertEqual(sorted(index.tolist()), [1, 2])


if __name__ == '__main__':
    unittest.main()
