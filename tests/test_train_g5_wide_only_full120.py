import unittest
from pathlib import Path

import torch
from torch import nn

from tools import train_g5_wide_only_full120 as entry


class WideOnlyTests(unittest.TestCase):
    def test_strict_subset(self):
        model = nn.Linear(2, 2)
        state = {key: torch.ones_like(value) for key, value in model.state_dict().items()}
        state.update({'frontend.weight': torch.tensor(2), 'first_sampling_head.bias': torch.tensor(3)})
        removed = entry.load_common_state(model, state)
        self.assertEqual(set(removed), {'frontend.weight', 'first_sampling_head.bias'})
        self.assertTrue(torch.equal(model.weight, state['weight']))
        with self.assertRaises(ValueError):
            entry.load_common_state(model, dict(state, other=torch.tensor(0)))
        del state['bias']
        with self.assertRaises(ValueError):
            entry.load_common_state(model, state)

    def test_actual_model(self):
        from src.core import YAMLConfig
        from src.zoo.dfine.all_layer_strip import DFINEAllLayerStrip

        cfg = YAMLConfig(str(Path(entry.ROOT) / 'configs/query_research/g5_wide_only_full120.yml'))
        entry.validate_protocol(cfg)
        raw = cfg.model
        self.assertIs(type(raw), DFINEAllLayerStrip)
        self.assertFalse(any(hasattr(raw, key) for key in ('frontend', 'first_sampling_head', 'boundary_content')))
        self.assertEqual(entry.wide.freeze_unused_encoders(raw), 249920)
        self.assertEqual(raw.decoder.num_queries, 300)
        self.assertFalse(raw.decoder.learn_query_content)
        self.assertTrue(all(torch.count_nonzero(h.score_head[-1].weight) == 0 for h in raw.refiner.heads))
