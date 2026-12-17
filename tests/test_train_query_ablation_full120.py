import copy
import unittest

from src.core import YAMLConfig
from tools import train_query_ablation_full120 as entry


class TrainingProtocolTests(unittest.TestCase):
    def test_variant_config(self):
        for variant in ('cq', 'q'):
            path = entry.ROOT / f'configs/query_research/{variant}_only_full120.yml'
            cfg = YAMLConfig(str(path))
            entry.validate_protocol(cfg, variant)
            with self.assertRaises(ValueError):
                entry.validate_protocol(cfg, 'q' if variant == 'cq' else 'cq')
            cfg.yaml_cfg['query_ablation_training']['lr_decay_start'] = 80
            with self.assertRaises(ValueError):
                entry.validate_protocol(cfg, variant)

    def test_gate_rejects_wrong_variant_missing_step_or_duplicate_rank(self):
        steps = [dict(step=i, resolution=res, encoder_candidates=300)
                 for i, res in enumerate((800, 640, 800), 1)]
        report = dict(passed=True, protocol=entry.training_protocol('q'), ranks=[
            dict(passed=True, rank=i, steps=steps) for i in range(8)])
        entry.validate_preflight_report(report, 'q')
        duplicate = copy.deepcopy(report)
        duplicate['ranks'][0]['rank'] = 1
        incomplete = copy.deepcopy(report)
        incomplete['ranks'][0]['steps'] = steps[:2]
        for variant, bad in [('cq', report), ('q', duplicate), ('q', incomplete)]:
            with self.assertRaises(RuntimeError):
                entry.validate_preflight_report(bad, variant)
