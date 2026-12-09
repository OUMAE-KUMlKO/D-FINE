import copy
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch


class TinyLoader:
    def __init__(self):
        self.epochs = []
        self.sampler = SimpleNamespace(set_epoch=mock.Mock())

    def __len__(self):
        return 2

    def set_epoch(self, epoch):
        self.epochs.append(epoch)


class EmaFinetuneTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.finetune_query_boundary_content_ema'),
                             'single-layer EMA finetuning is missing')
        self.module = importlib.import_module('tools.finetune_query_boundary_content_ema')

    def fresh_solver(self):
        from src.optim.ema import ModelEMA
        from src.optim.warmup import LinearWarmup
        solver = object.__new__(self.module.EmaFinetuneSolver)
        solver.model = torch.nn.Linear(1, 1)
        solver.ema = ModelEMA(solver.model, decay=.9999, warmups=1000)
        solver.optimizer = torch.optim.AdamW([
            dict(params=[solver.model.weight], lr=1.25e-5),
            dict(params=[solver.model.bias], lr=2.5e-4)], weight_decay=1.25e-4)
        solver.lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(solver.optimizer, [500], gamma=.1)
        solver.lr_warmup_scheduler = LinearWarmup(solver.lr_scheduler, 500)
        solver.last_epoch = -1
        solver.scaler = SimpleNamespace(get_scale=lambda: 256.)
        solver.successful_updates = 0
        return solver

    def test_selects_source_ema_instead_of_lower_raw_and_ignores_old_optimizer(self):
        raw = {f'base.{i}': torch.zeros(1) for i in range(1272)}
        raw.update({f'boundary_content.head.{i}': torch.zeros(1) for i in range(12)})
        ema = {key: value+1 for key, value in raw.items()}
        checkpoint = dict(model=raw, ema=dict(module=ema, updates=35552),
            optimizer=dict(state={0: dict(step=35541)}), completed_epochs=88, epoch=87,
            metrics=dict(coco_eval_bbox=[.30458]*12), raw_metrics=dict(coco_eval_bbox=[.26373]*12))
        weights, info = self.module.source_ema_initialization(checkpoint)
        self.assertIs(weights, ema)
        self.assertTrue(all(torch.equal(value, torch.ones(1)) for value in weights.values()))
        self.assertEqual(info['initialization_component'], 'ema')
        self.assertEqual(info['source_completed_epochs'], 88)
        self.assertEqual(info['reference_metrics'], [.30458]*12)
        self.assertFalse(info['source_optimizer_loaded'])
        with self.assertRaises(ValueError):
            self.module.source_ema_initialization(dict(checkpoint, ema=dict(module=raw, updates=0), completed_epochs=80))

    def test_fresh_optimizer_has_no_old_moments_or_ema_history(self):
        solver = self.fresh_solver()
        self.module.validate_fresh_training_state(solver)
        self.assertEqual(solver.optimizer.state_dict()['state'], {})
        self.assertEqual(solver.ema.updates, 0)
        solver.optimizer.zero_grad(set_to_none=True)
        sum(parameter.square().sum() for parameter in solver.model.parameters()).backward()
        solver.optimizer.step()
        with self.assertRaises(ValueError): self.module.validate_fresh_training_state(solver)
        solver = self.fresh_solver()
        solver.ema.updates = 35552
        with self.assertRaises(ValueError): self.module.validate_fresh_training_state(solver)

    def test_scaled_fresh_warmup_reaches_low_rates_without_scheduler_rebound(self):
        solver = self.fresh_solver()
        rates = self.module.configure_fresh_learning_rates(solver.optimizer,
            solver.lr_scheduler, solver.lr_warmup_scheduler)
        self.assertEqual(rates, [1.25e-6, 2.5e-5])
        self.assertEqual(solver.optimizer.state_dict()['state'], {})
        self.assertEqual(solver.lr_warmup_scheduler.last_step, 0)
        self.assertEqual(solver.lr_scheduler.base_lrs, rates)
        self.assertEqual(solver.lr_scheduler._last_lr, rates)
        self.assertEqual(solver.lr_warmup_scheduler.warmup_end_values, rates)
        for group, target in zip(solver.optimizer.param_groups, rates):
            self.assertAlmostEqual(group['lr'], target/500)
        for step in range(502):
            solver.optimizer.zero_grad(set_to_none=True)
            sum(parameter.square().sum() for parameter in solver.model.parameters()).backward()
            solver.optimizer.step()
            solver.lr_warmup_scheduler.step()
            if step in (403, 501): solver.lr_scheduler.step()
            self.assertTrue(all(group['lr'] <= target for group, target in zip(solver.optimizer.param_groups, rates)))
        self.assertEqual([group['lr'] for group in solver.optimizer.param_groups], rates)
        self.assertTrue(solver.lr_warmup_scheduler.finished())
        self.assertEqual({int(state['step']) for state in solver.optimizer.state.values()}, {502})

    def test_local_epochs_and_data_epochs_advance_separately_without_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            solver = self.fresh_solver()
            rates = self.module.configure_fresh_learning_rates(solver.optimizer,
                solver.lr_scheduler, solver.lr_warmup_scheduler)
            solver.output_dir = Path(directory)
            solver.cfg = SimpleNamespace(epochs=32, clip_max_norm=.1, print_freq=10)
            solver.train_dataloader = TinyLoader()
            solver.criterion, solver.device, solver.writer = None, 'cpu', None
            solver.load_resume_state = mock.Mock(side_effect=AssertionError('finetuning must not resume'))
            solver.state_dict = lambda: dict(last_epoch=solver.last_epoch,
                model=copy.deepcopy(solver.model.state_dict()), ema=solver.ema.state_dict(),
                optimizer=solver.optimizer.state_dict(), scaler=dict(scale=256.),
                lr_scheduler=solver.lr_scheduler.state_dict(),
                lr_warmup_scheduler=solver.lr_warmup_scheduler.state_dict())
            initial = {key: dict(coco_eval_bbox=[.30458]*12) for key in ('raw', 'ema')}
            seen = []

            def train_epoch(model, criterion, loader, optimizer, device, epoch, **kwargs):
                seen.append(epoch)
                skipped = int(epoch == 88)
                for step in range(len(loader)):
                    if not (epoch == 88 and step == 0):
                        optimizer.zero_grad(set_to_none=True)
                        sum(parameter.square().sum() for parameter in model.parameters()).backward()
                        optimizer.step()
                        solver.successful_updates += 1
                    kwargs['ema'].update(model)
                    kwargs['lr_warmup_scheduler'].step()
                return dict(optimizer_updates=len(loader)-skipped, optimizer_skipped_steps=skipped)

            solver.evaluate_components = lambda epoch: {
                key: dict(coco_eval_bbox=[.30458-(epoch-87)*.0001]*12) for key in initial}
            with mock.patch.object(self.module, 'train_one_epoch', side_effect=train_epoch), \
                    mock.patch.object(self.module.dist_utils, 'is_main_process', return_value=True), \
                    mock.patch.object(torch.distributed, 'barrier'):
                solver.run_epochs(initial, rates)
            self.assertEqual(seen, list(range(88, 120)))
            self.assertEqual(solver.train_dataloader.epochs, seen)
            self.assertEqual([call.args[0] for call in solver.train_dataloader.sampler.set_epoch.call_args_list], seen)
            solver.load_resume_state.assert_not_called()
            self.assertEqual(solver.last_epoch, 31)
            self.assertEqual(solver.ema.updates, 64)
            self.assertEqual({int(state['step']) for state in solver.optimizer.state.values()}, {63})
            status = json.loads((Path(directory)/'status.json').read_text())
            self.assertEqual((status['local_epoch'], status['data_epoch']), (31, 119))
            self.assertEqual((status['finetune_completed_epochs'], status['data_completed_epochs']), (32, 120))
            self.assertEqual((status['attempted_updates'], status['optimizer_updates'], status['skipped_updates']), (64, 63, 1))
            best = torch.load(Path(directory)/'best_ema.pth', weights_only=False)
            self.assertEqual(best['last_epoch'], -1)
            self.assertEqual(best['optimizer']['state'], {})


if __name__ == '__main__':
    unittest.main()
