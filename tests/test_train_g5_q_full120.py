import copy
from pathlib import Path
from unittest.mock import Mock, patch

import unittest
from tempfile import TemporaryDirectory
import torch

from src.core import YAMLConfig
from src.core.yaml_utils import load_config
from tools import train_g5_q_full120 as entry


CONFIG = entry.ROOT / 'configs/query_research/g5_q_full120.yml'


class G5QTrainingTests(unittest.TestCase):
    def test_protocol_and_trained_checkpoint_rejection(self):
        # Isolate the loader's default merge dictionary from other protocol tests.
        isolated = patch('src.core.yaml_config.load_config', side_effect=lambda path: load_config(path, {}))
        isolated.start()
        self.addCleanup(isolated.stop)
        cfg = YAMLConfig(str(CONFIG))
        entry.validate_protocol(cfg)
        cfg.yaml_cfg['query_ablation']['c_selection'] = True
        with self.assertRaises(ValueError):
            entry.validate_protocol(cfg)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'trained.pth'
        torch.save(dict(checkpoint_role=entry.native.INITIALIZATION_ROLE, seed=0, variant='sampling',
                        optimization_steps=1, model={}), path)
        with self.assertRaisesRegex(ValueError, 'zero optimization steps'):
            entry.build_fresh_model(CONFIG, path)


    def test_report_requires_native_queries_on_three_steps_and_all_ranks(self):
        steps = [dict(step=i, input_image_size=[size, size], encoding_image_size=[size, size],
                      encoder_candidates=300) for i, size in enumerate((800, 640, 800), 1)]
        report = dict(g5_q_passed=True, passed=True, wide_evidence_passed=True, protocol=entry.POLICY,
                      ranks=[dict(rank=i, passed=True, steps=copy.deepcopy(steps)) for i in range(8)])
        entry.validate_preflight_report(report)
        report['ranks'][7]['steps'][-1]['encoder_candidates'] = 1200
        with self.assertRaises(RuntimeError):
            entry.validate_preflight_report(report)


    def test_checkpoint_and_epoch_record_have_g5_q_identity(self):
        solver = Mock(last_epoch=0, output_dir=Path('run'), provenance={'variant': 'g5_q'})
        solver.state_dict.return_value = {}
        record = dict(checkpoint_role=entry.wide.POLICY['method'])
        with patch.object(entry.wide, 'capture_rank_rng', return_value={}), \
             patch.object(entry.dist_utils, 'all_gather', return_value=[{}]), \
             patch.object(entry.dist_utils, 'is_main_process', return_value=True), \
             patch.object(torch, 'save') as save:
            entry.G5QSolver.save_checkpoints(solver, record, {'ema': True})
        assert record == dict(checkpoint_role=entry.POLICY['method'], **entry.ABLATION)
        state = save.call_args.args[0]
        assert state['training_protocol']['c_selection'] is False
        assert state['checkpoint_role'] == 'g5_q_scratch120'
