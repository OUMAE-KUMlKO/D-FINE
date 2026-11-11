"""CPU checks for scratch initialization and the archived training adapter."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from src.core import YAMLConfig
from src.optim.ema import ModelEMA
from src.optim.warmup import LinearWarmup
from tools.train_boundary_query_scratch import (
    ScratchSolver, build_seeded_model, record_epoch, train_one_epoch,
    validate_optimizer,
)


class ToyModel(nn.Module):
    def __init__(self, frontend=False):
        super().__init__()
        self.backbone = nn.Linear(2, 2)
        self.decoder = nn.Linear(2, 1)
        if frontend:
            self.frontend = nn.Linear(2, 1)

    def forward(self, samples, targets=None):
        return {'prediction': self.decoder(self.backbone(samples)).half()}


class ToyConfig:
    def __init__(self, frontend=False):
        self.frontend = frontend
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = ToyModel(self.frontend)
        return self._model


class ToyCriterion(nn.Module):
    def forward(self, outputs, targets, **kwargs):
        assert outputs['prediction'].dtype == torch.float32
        return {'loss_mse': (outputs['prediction'] - 1).square().mean()}


class ControlledScaler:
    """Deterministic overflow injection without CUDA."""
    def __init__(self, skip_first=False):
        self.value = 1024.
        self.steps = 0
        self.skip_first = skip_first

    def scale(self, loss):
        return loss

    def unscale_(self, optimizer):
        pass

    def get_scale(self):
        return self.value

    def step(self, optimizer):
        if not (self.skip_first and self.steps == 0):
            optimizer.step()

    def update(self):
        if self.skip_first and self.steps == 0:
            self.value /= 2
        self.steps += 1


class ScratchTrainingTests(unittest.TestCase):
    def test_paired_init_keeps_common_weights_and_training_rng(self):
        torch.manual_seed(123)
        before = torch.get_rng_state().clone()
        control = build_seeded_model(ToyConfig(False))
        torch.testing.assert_close(torch.get_rng_state(), before)
        frontend = build_seeded_model(ToyConfig(True))
        torch.testing.assert_close(torch.get_rng_state(), before)
        for key, value in control.state_dict().items():
            torch.testing.assert_close(frontend.state_dict()[key], value, rtol=0, atol=0)

    def test_original_config_groups_include_frontend_at_standard_lr(self):
        model = ToyModel(True)
        cfg = dict(type='AdamW', lr=2.5e-4, weight_decay=1.25e-4,
                   params=[dict(params='^backbone\\.', lr=1.25e-5)])
        groups = YAMLConfig.get_optim_params(cfg, model)
        optimizer = torch.optim.AdamW(groups, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        validate_optimizer(model, optimizer)
        lrs = {id(p): group['lr'] for group in optimizer.param_groups for p in group['params']}
        self.assertEqual(lrs[id(model.frontend.weight)], 2.5e-4)
        self.assertEqual(lrs[id(model.backbone.weight)], 1.25e-5)
        optimizer.param_groups[-1]['lr'] = 1e-3
        with self.assertRaisesRegex(ValueError, 'learning rate'):
            validate_optimizer(model, optimizer)

    def test_warmup_advances_each_batch_but_ema_only_on_real_steps(self):
        model = ToyModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-4)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[500])
        warmup = LinearWarmup(scheduler, warmup_duration=2)
        ema = ModelEMA(model, decay=.9999, warmups=1000)
        batches = [(torch.ones(2, 2), []) for _ in range(2)]
        stats = train_one_epoch(model, ToyCriterion(), batches, optimizer, torch.device('cpu'),
                                epoch=0, max_norm=.1, ema=ema, scaler=ControlledScaler(True),
                                lr_warmup_scheduler=warmup, print_freq=100)
        self.assertEqual(stats['optimizer_updates'], 1)
        self.assertEqual(stats['optimizer_skipped_steps'], 1)
        self.assertEqual(ema.updates, 1)
        self.assertEqual(warmup.last_step, 2)
        self.assertTrue(warmup.finished())
        self.assertEqual(scheduler.last_epoch, 0)  # Epoch-level step belongs to native fit.
        self.assertEqual(optimizer.param_groups[0]['lr'], 2.5e-4)

    def test_full_stage_state_restore_and_outer_epoch_record(self):
        with tempfile.TemporaryDirectory() as directory:
            solver = ScratchSolver(SimpleNamespace(seed=0, yaml_cfg={}))
            solver.model = ToyModel()
            solver.optimizer = torch.optim.AdamW(solver.model.parameters(), lr=2.5e-4)
            solver.lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(solver.optimizer, milestones=[500])
            solver.lr_warmup_scheduler = LinearWarmup(solver.lr_scheduler, warmup_duration=500)
            solver.ema = ModelEMA(solver.model, decay=.9999, warmups=1000)
            solver.scaler = torch.cuda.amp.GradScaler(enabled=False)
            solver.output_dir = Path(directory)
            solver.train_dataloader = SimpleNamespace(epoch=72)
            solver.last_epoch = 7
            for p in solver.model.parameters():
                p.grad = torch.ones_like(p)
            solver.optimizer.step()
            solver.lr_warmup_scheduler.step()
            solver.ema.update(solver.model)
            expected = copy.deepcopy(solver.state_dict())
            path = solver.output_dir / 'best_stg1.pth'
            torch.save(expected, path)
            with torch.no_grad():
                for p in solver.model.parameters():
                    p.add_(9)
            solver.ema.updates = 999
            solver.ema.decay = .9998
            solver.optimizer.param_groups[0]['lr'] = 1.
            solver.lr_scheduler.last_epoch = 99
            solver.lr_warmup_scheduler.last_step = 999
            solver.last_epoch = 71
            solver.load_resume_state(str(path))
            self.assertEqual(solver.last_epoch, 7)
            self.assertEqual(solver.ema.updates, 1)
            self.assertEqual(solver.ema.decay, .9998)
            self.assertEqual(solver.lr_scheduler.last_epoch, expected['lr_scheduler']['last_epoch'])
            self.assertEqual(solver.lr_warmup_scheduler.last_step, expected['lr_warmup_scheduler']['last_step'])
            self.assertEqual(solver.optimizer.param_groups[0]['lr'], expected['optimizer']['param_groups'][0]['lr'])
            for key, value in expected['model'].items():
                torch.testing.assert_close(solver.model.state_dict()[key], value)
            restored_step = next(iter(solver.optimizer.state.values()))['step']
            self.assertEqual(restored_step.item(), 1)
            # Native fit owns progress after a reload; recorder uses its outer epoch.
            solver.last_epoch = 72
            best = record_epoch(solver, 72, {'coco_eval_bbox': [.2]}, {'optimizer_updates': 1}, float('-inf'))
            self.assertEqual(best, .2)
            metrics = json.loads((solver.output_dir / 'metrics.jsonl').read_text())
            self.assertEqual(metrics['epoch'], 72)
            self.assertEqual(metrics['completed_epochs'], 73)
            self.assertEqual(torch.load(solver.output_dir / 'best.pth')['last_epoch'], 72)
            event = json.loads((solver.output_dir / 'stage_reload_events.jsonl').read_text())
            self.assertEqual(event['outer_epoch'], 72)
            self.assertEqual(event['restored_epoch'], 7)


if __name__ == '__main__':
    unittest.main()
