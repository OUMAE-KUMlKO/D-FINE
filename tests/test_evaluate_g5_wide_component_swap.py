import unittest

import torch

from tools import evaluate_g5_wide_component_swap as runner


class G5WideComponentSwapTests(unittest.TestCase):
    def setUp(self):
        self.decoder = 'decoder.decoder.layers.0.weight'
        self.g5 = 'refiner.heads.0.projection.weight'
        self.unused = 'refiner.heads.1.strip_encoder.0.weight'
        self.frozen = 'backbone.block.weight'
        self.first = {
            self.decoder: torch.tensor(1.), self.g5: torch.tensor(2.),
            self.unused: torch.tensor(3.), self.frozen: torch.tensor(4.),
        }
        self.second = dict(self.first, **{self.decoder: torch.tensor(5.), self.g5: torch.tensor(6.)})

    def test_swaps_only_the_two_predefined_component_donors(self):
        changed = runner.validate_state_pair(self.first, self.second, {self.decoder, self.g5})
        self.assertEqual(changed, {'decoder': 1, 'g5': 1})
        first_decoder = runner.combine_states(self.first, self.second)
        second_decoder = runner.combine_states(self.second, self.first)
        self.assertEqual((first_decoder[self.decoder].item(), first_decoder[self.g5].item()), (1., 6.))
        self.assertEqual((second_decoder[self.decoder].item(), second_decoder[self.g5].item()), (5., 2.))
        self.assertEqual(first_decoder[self.frozen].item(), 4.)

    def test_rejects_frozen_drift_even_if_wrongly_marked_trainable(self):
        self.second[self.unused] = torch.tensor(7.)
        with self.assertRaisesRegex(ValueError, 'frozen'):
            runner.validate_state_pair(self.first, self.second, set(self.first))

    def test_rejects_storage_alias_crossing_component_boundary(self):
        self.first[self.g5] = self.first[self.decoder].view(())
        with self.assertRaisesRegex(ValueError, 'alias'):
            runner.assert_no_crossing_aliases(self.first)


if __name__ == '__main__':
    unittest.main()
