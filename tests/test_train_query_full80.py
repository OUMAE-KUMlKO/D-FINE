"""CPU checks for fresh initialization and native stage rollback observations."""
from copy import deepcopy
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from torch import nn


def protocol_config():
    return dict(epochs=80, seed=0, last_epoch=-1, resume=None, tuning=None,
                model='DFINEBoundaryScore', HGNetv2=dict(pretrained=True),
                train_dataloader=dict(total_batch_size=16),
                val_dataloader=dict(total_batch_size=32),
                DFINETransformer=dict(num_queries=300, num_layers=6, num_points=[3, 6, 3]),
                DFINECriterion=dict(weight_dict=dict(loss_ddf=0)),
                DFINEBoundaryScore=dict(first_sampling=True, first_sampling_max_pixels=2.,
                    use_query_content=False, content_attention=False, use_boundary_score=True,
                    query_pool_size=1200),
                use_amp=True, use_ema=True, sync_bn=True,
                optimizer=dict(type='AdamW', lr=2.5e-4, weight_decay=1.25e-4),
                ema=dict(decay=.9999, warmups=1000),
                lr_scheduler=dict(type='MultiStepLR', milestones=[500]),
                lr_warmup_scheduler=dict(warmup_duration=500),
                scaler=dict(init_scale=256))


class LazyConfig:
    def __init__(self):
        self.yaml_cfg = protocol_config()
        self.resume = self.tuning = None
        self.last_epoch = -1
        self.epochs = 80
        self.seed = 0
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = nn.Linear(2, 2)
        return self._model


class Full80Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = importlib.import_module('tools.train_query_full80')

    def test_initialization_strict_load_preserves_rng_and_rejects_trained_states(self):
        from src import core
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'init.pth'
            initial = dict(checkpoint_role='backbone_only_random_detector_initialization',
                           optimization_steps=0, seed=0, variant='sampling',
                           backbone_pretrained='/tmp/hgnetv2_b4_pretrained.pth',
                           model=nn.Linear(2, 2).state_dict())
            torch.save(initial, path)
            cfg = LazyConfig()
            before = torch.get_rng_state().clone()
            with mock.patch.object(core, 'YAMLConfig', return_value=cfg):
                result, model, provenance = self.runner.build_fresh_model('cfg.yml', path, 'sampling')
            self.assertIs(result, cfg)
            self.assertIs(model, cfg.model)
            self.assertFalse(cfg.yaml_cfg['HGNetv2']['pretrained'])
            torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
            for key, value in initial['model'].items():
                torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
            self.assertTrue(provenance['strict_load'])
            self.assertEqual(provenance['backbone_source'], initial['backbone_pretrained'])
            for change in (dict(checkpoint_role='trained'), dict(optimization_steps=1),
                           dict(seed=1), dict(variant='v256'), dict(ema={}),
                           dict(model={'unexpected': torch.zeros(1)})):
                bad = deepcopy(initial)
                bad.update(change)
                torch.save(bad, path)
                with self.subTest(change=list(change)), mock.patch.object(core, 'YAMLConfig', return_value=LazyConfig()):
                    with self.assertRaises((ValueError, RuntimeError)):
                        self.runner.build_fresh_model('cfg.yml', path, 'sampling')

    def test_v256_requires_feature_values_and_sampling_requires_no_content(self):
        cfg = LazyConfig()
        cfg.yaml_cfg['DFINEBoundaryScore'].update(
            first_sampling=False, use_query_content=True, content_attention=True,
            content_attention_value_source='feature', content_attention_fixed_mass=None,
            detach_content_evidence=False)
        self.runner.validate_protocol(cfg, 'v256')
        with self.assertRaises(ValueError):
            self.runner.validate_protocol(cfg, 'sampling')
        cfg.yaml_cfg['DFINEBoundaryScore']['content_attention_value_source'] = 'evidence'
        with self.assertRaises(ValueError):
            self.runner.validate_protocol(cfg, 'v256')

    def test_fp32_hook_casts_nested_outputs_and_keeps_targets(self):
        class Criterion(nn.Module):
            def forward(self, outputs, targets, epoch=0):
                return outputs, targets, epoch
        criterion = Criterion()
        handle = criterion.register_forward_pre_hook(self.runner.criterion_fp32_inputs, with_kwargs=True)
        targets = [{'labels': torch.tensor([1])}]
        outputs, result_targets, epoch = criterion({'aux': [torch.ones(2).half()]}, targets, epoch=72)
        self.assertEqual(outputs['aux'][0].dtype, torch.float32)
        self.assertIs(result_targets, targets)
        self.assertEqual(epoch, 72)
        handle.remove()

    def test_native_fit_saves_evaluated_epoch79_before_stage2_reload(self):
        from src.optim.ema import ModelEMA
        from src.solver import det_solver
        with tempfile.TemporaryDirectory() as directory:
            model = nn.Linear(1, 1, bias=False)
            cfg = SimpleNamespace(model=model, epochs=80, clip_max_norm=.1,
                                  print_freq=100, checkpoint_freq=100,
                                  yaml_cfg={'DFINECriterion': {'log_ddf_diagnostics': True}})
            solver = self.runner.Full80Solver(cfg)
            solver.model = model
            solver.ema = ModelEMA(model)
            solver.last_epoch = 71
            solver.output_dir = Path(directory)
            solver.train = lambda: None
            solver.use_wandb = False
            solver.writer = solver.criterion = solver.postprocessor = solver.evaluator = None
            solver.device = torch.device('cpu')
            solver.scaler = None
            solver.optimizer = torch.optim.SGD(model.parameters(), lr=.1)
            solver.lr_scheduler = SimpleNamespace(step=lambda: None)
            solver.lr_warmup_scheduler = SimpleNamespace(finished=lambda: True)
            solver.train_dataloader = SimpleNamespace(set_epoch=lambda epoch: None,
                collate_fn=SimpleNamespace(stop_epoch=72, ema_restart_decay=.9999))
            solver.val_dataloader = []
            reloads = []
            def reload(epoch, reason):
                reloads.append((epoch, reason))
                solver.last_epoch = 13
                solver.model.weight.data.fill_(-1)
                solver.ema.module.weight.data.fill_(-2)
                return {'outer_epoch': epoch, 'reason': reason}
            solver._load_stage_checkpoint = reload
            def train(model, criterion, loader, optimizer, device, epoch, **kwargs):
                model.weight.data.fill_(epoch)
                solver.ema.module.weight.data.fill_(100 + epoch)
                return {'optimizer_updates': 3, 'optimizer_skipped_steps': 1}
            def evaluate(*args, **kwargs):
                epoch = kwargs.get('epoch', args[6] if len(args) > 6 else None)
                ap = .01 if epoch == 79 else epoch / 1000
                return {'coco_eval_bbox': [ap] * 12}, None
            with mock.patch.object(det_solver, 'train_one_epoch', side_effect=train) as native_train, \
                    mock.patch.object(det_solver, 'evaluate', side_effect=evaluate) as native_eval:
                with self.runner.native_adapters(solver):
                    solver.fit()
                self.assertIs(det_solver.train_one_epoch, native_train)
                self.assertIs(det_solver.evaluate, native_eval)
            last = torch.load(solver.output_dir / 'evaluated/last.pth', weights_only=False)
            self.assertEqual((last['epoch'], last['completed_epochs']), (79, 80))
            self.assertNotEqual(last['native_last_epoch'], 79)
            self.assertEqual(last['model']['weight'].item(), 79)
            self.assertEqual(last['ema']['module']['weight'].item(), 179)
            self.assertEqual(last['metrics']['coco_eval_bbox'], [.01] * 12)
            self.assertNotIn('optimizer', last)
            rows = [json.loads(line) for line in (solver.output_dir / 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([row['epoch'] for row in rows], list(range(72, 80)))
            self.assertEqual(rows[-1]['total_optimizer_updates'], 24)
            self.assertEqual(rows[-1]['total_skipped_updates'], 8)
            self.assertEqual(rows[-1]['completed_epochs'], 80)
            self.assertIn((72, 'stage_transition'), reloads)
            self.assertIn((79, 'stage2_ema_refresh'), reloads)
            self.assertEqual(solver.model.weight.item(), -1)
            best = torch.load(solver.output_dir / 'evaluated/best.pth', weights_only=False)
            self.assertEqual(best['epoch'], 78)
            self.assertEqual(best['ema']['module']['weight'].item(), 178)


if __name__ == '__main__':
    unittest.main()
