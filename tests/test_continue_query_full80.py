"""Continuation preserves optimizer history and executes exactly epochs 80..119."""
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

from src.optim.ema import ModelEMA
from src.optim.warmup import LinearWarmup


def training_state():
    model = nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [500], gamma=.1)
    warmup = LinearWarmup(scheduler, 500)
    warmup.last_step = 32320
    optimizer.param_groups[0]['lr'] = 2.5e-4
    model(torch.ones(1, 1)).sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    ema = ModelEMA(model, decay=.9999, warmups=1000)
    ema.updates = 32320
    state = dict(last_epoch=79, model=model.state_dict(), ema=ema.state_dict(),
                 optimizer=optimizer.state_dict(), lr_scheduler=scheduler.state_dict(),
                 lr_warmup_scheduler=warmup.state_dict(),
                 scaler={'scale': 512., 'growth_factor': 2., 'backoff_factor': .5,
                         'growth_interval': 2000, '_growth_tracker': 60})
    return model, optimizer, scheduler, warmup, ema, state


class ContinueFull80Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = importlib.import_module('tools.continue_query_full80')

    def test_full_resume_required_and_ema_counter_preserved(self):
        model, optimizer, scheduler, warmup, ema, state = training_state()
        for key in ('model', 'ema', 'optimizer', 'scaler', 'lr_scheduler',
                    'lr_warmup_scheduler', 'last_epoch'):
            bad = deepcopy(state)
            bad.pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.runner.validate_resume_state(bad)
        bad = deepcopy(state)
        bad['last_epoch'] = 71
        with self.assertRaises(ValueError):
            self.runner.validate_resume_state(bad)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'resume.pth'
            torch.save(state, path)
            solver = self.runner.ContinuationSolver(SimpleNamespace())
            solver.model, solver.optimizer = model, optimizer
            solver.lr_scheduler, solver.lr_warmup_scheduler = scheduler, warmup
            solver.ema = ema
            solver.scaler = SimpleNamespace(load_state_dict=lambda value: None)
            solver.last_epoch = -1
            solver.ema.updates = 0
            solver.load_resume_state(str(path))
        self.assertEqual(solver.last_epoch, 79)
        self.assertEqual(solver.ema.updates, 32320)
        self.assertEqual(solver.resume_metadata['optimizer_updates'], 1)

    def test_lower_lr_does_not_reset_moments_steps_or_warmup(self):
        _, optimizer, scheduler, warmup, _, state = training_state()
        scheduler.last_epoch = 80
        scheduler._last_lr = [2.5e-4]
        before = deepcopy(optimizer.state_dict()['state'])
        self.runner.reduce_learning_rates(optimizer, scheduler, warmup)
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'], 2.5e-5)
        self.assertAlmostEqual(optimizer.param_groups[0]['initial_lr'], 2.5e-5)
        self.assertEqual(scheduler.base_lrs, [2.5e-5])
        self.assertEqual(scheduler.get_last_lr(), [2.5e-5])
        self.assertEqual(warmup.warmup_end_values, [2.5e-5])
        self.assertEqual((scheduler.last_epoch, warmup.last_step), (80, 32320))
        for key, value in before.items():
            for field, expected in value.items():
                torch.testing.assert_close(optimizer.state_dict()['state'][key][field], expected,
                                           rtol=0, atol=0)
        warmup.step()
        scheduler.step()
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'], 2.5e-5)

    def test_references_keep_raw_and_ema_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.references(Path(directory))
            refs = self.runner.load_references(*paths)
            self.assertEqual(refs['ema']['coco_eval_bbox'], [.3]*12)
            self.assertEqual(refs['raw']['coco_eval_bbox'], [.2]*12)
            raw = json.loads(paths[1].read_text())
            raw['checkpoint_load']['component'] = 'ema.module'
            paths[1].write_text(json.dumps(raw))
            with self.assertRaises(ValueError):
                self.runner.load_references(*paths)

    def evaluation_solver(self):
        solver = self.runner.ContinuationSolver(SimpleNamespace())
        solver.model = nn.Linear(1, 1)
        solver.model.bias.requires_grad_(False)
        solver.ema = ModelEMA(solver.model)
        solver.criterion = solver.postprocessor = solver.evaluator = None
        solver.val_dataloader = []
        solver.device = torch.device('cpu')
        return solver

    def test_evaluation_freezes_flags_temporarily_and_training_still_updates(self):
        solver = self.evaluation_solver()
        flags = [p.requires_grad for p in solver.model.parameters()]
        original = {key: value.clone() for key, value in solver.model.state_dict().items()}

        def evaluate(module, *args, **kwargs):
            self.assertTrue(all(not p.requires_grad for p in module.parameters()))
            return {'coco_eval_bbox': [.3]*12}, None

        with mock.patch.object(self.runner, 'evaluate', side_effect=evaluate) as ev:
            metrics = solver.evaluate_components(79)
        self.assertEqual(ev.call_count, 2)
        self.assertEqual(set(metrics), {'ema', 'raw'})
        self.assertEqual([p.requires_grad for p in solver.model.parameters()], flags)
        self.assertTrue(all(not p.requires_grad for p in solver.ema.module.parameters()))
        for key, value in solver.model.state_dict().items():
            torch.testing.assert_close(value, original[key], rtol=0, atol=0)
        optimizer = torch.optim.SGD(solver.model.parameters(), lr=.1)
        solver.model(torch.ones(1, 1)).sum().backward()
        optimizer.step()
        self.assertFalse(torch.equal(solver.model.weight, original['weight']))
        torch.testing.assert_close(solver.model.bias, original['bias'], rtol=0, atol=0)
        self.assertIsNone(solver.model.bias.grad)

    def test_evaluation_failure_restores_original_parameter_flags(self):
        solver = self.evaluation_solver()
        flags = [p.requires_grad for p in solver.model.parameters()]

        def evaluate(module, *args, **kwargs):
            self.assertTrue(all(not p.requires_grad for p in module.parameters()))
            if module is solver.model:
                raise RuntimeError('evaluation failed')
            return {'coco_eval_bbox': [.3]*12}, None

        with mock.patch.object(self.runner, 'evaluate', side_effect=evaluate):
            with self.assertRaisesRegex(RuntimeError, 'evaluation failed'):
                solver.evaluate_components(79)
        self.assertEqual([p.requires_grad for p in solver.model.parameters()], flags)
        self.assertTrue(all(not p.requires_grad for p in solver.ema.module.parameters()))

    def references(self, root):
        paths = []
        for component, value in [('ema.module', .3), ('model', .2)]:
            path = root/(component+'.json')
            path.write_text(json.dumps(dict(passed=True, checkpoint='/previous/evaluated/last.pth',
                checkpoint_load=dict(component=component, epoch=79), precision='FP32',
                world_size=8, total_batch_size=32,
                enabled_metrics={'coco_eval_bbox': [value]*12})))
            paths.append(path)
        return paths

    def test_exactly_forty_epochs_with_raw_ema_and_full_last_save(self):
        model, optimizer, scheduler, warmup, ema, _ = training_state()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            solver = self.runner.ContinuationSolver(SimpleNamespace(
                epochs=120, clip_max_norm=.1, print_freq=50, seed=0))
            solver.model, solver.optimizer = model, optimizer
            solver.lr_scheduler, solver.lr_warmup_scheduler = scheduler, warmup
            solver.ema, solver.device = ema, torch.device('cpu')
            solver.last_epoch, solver.output_dir = 79, root
            solver.scaler = SimpleNamespace(state_dict=lambda: {'scale':512.})
            solver.criterion = solver.postprocessor = solver.evaluator = solver.writer = None
            class Loader:
                def __len__(self):
                    return 3
                def set_epoch(self, epoch):
                    self.epoch = epoch
            solver.train_dataloader = Loader()
            solver.val_dataloader = []
            solver.resume_metadata = dict(optimizer_updates=32308, ema_updates=32320)
            solver.lr_change = dict(factor=.1, after=[2.5e-5])
            solver.train = lambda: None
            epochs = []
            def train(*args, **kwargs):
                epoch = args[5]
                epochs.append(epoch)
                solver.ema.updates += 3
                solver.model.weight.data.fill_(epoch)
                solver.ema.module.weight.data.fill_(epoch+100)
                return {'optimizer_updates':2, 'optimizer_skipped_steps':1, 'loss':1.}
            def evaluate(module, *args, **kwargs):
                if not epochs:
                    ap = .3 if module is ema.module else .2
                else:
                    # Falling metrics must not trigger any native rollback.
                    ap = .29 - .0001*epochs[-1] if module is ema.module else .19
                return {'coco_eval_bbox':[ap]*12}, None
            def forbidden_rollback(*args):
                raise AssertionError('rollback')
            solver._load_stage_checkpoint = forbidden_rollback
            with mock.patch.object(self.runner, 'train_one_epoch', side_effect=train), \
                    mock.patch.object(self.runner, 'evaluate', side_effect=evaluate) as ev:
                solver.fit(*self.references(root))
            self.assertEqual(epochs, list(range(80,120)))
            self.assertEqual(ev.call_count, 82)
            last = torch.load(root/'last.pth', weights_only=False)
            self.assertEqual((last['last_epoch'], last['epoch'], last['completed_epochs'],
                              last['continued_epochs']), (119,119,120,40))
            self.assertEqual(last['model']['weight'].item(),119)
            self.assertEqual(last['ema']['module']['weight'].item(),219)
            self.assertEqual(last['ema']['updates'],32440)
            for key in ('optimizer','scaler','lr_scheduler','lr_warmup_scheduler','raw_metrics','metrics'):
                self.assertIn(key,last)
            rows=[json.loads(line) for line in (root/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),40)
            self.assertEqual(rows[-1]['total_optimizer_updates'],32388)
            self.assertEqual(rows[-1]['continuation_optimizer_updates'],80)
            self.assertEqual(rows[-1]['continuation_skipped_updates'],40)
            self.assertEqual(json.loads((root/'status.json').read_text())['status'],'completed')
            best=torch.load(root/'best.pth',weights_only=False)
            self.assertEqual(best['epoch'],80)


if __name__ == '__main__':
    unittest.main()
