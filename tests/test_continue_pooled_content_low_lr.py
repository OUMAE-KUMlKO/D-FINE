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


def source_state(completed=73):
    model = {f'base.{i}': torch.zeros(1) for i in range(1272)}
    model.update({f'boundary_content.head.{i}': torch.zeros(1) for i in range(12)})
    model.update({f'boundary_content.point_head.{i}': torch.zeros(1) for i in range(8)})
    updates = completed * 404 - 5
    return dict(model=model, ema=dict(module={key: value+1 for key, value in model.items()},
                                     updates=completed*404),
        optimizer=dict(state={0: dict(step=torch.tensor(float(updates)))},
                       param_groups=[dict(lr=1.25e-5), dict(lr=2.5e-4)]),
        scaler=dict(scale=128.), lr_scheduler=dict(last_epoch=completed-1),
        lr_warmup_scheduler=dict(last_step=completed*404, warmup_duration=500),
        completed_epochs=completed, last_epoch=completed-1, epoch=completed-1,
        aggregation_order='pooled', stage2_rollback=False,
        optimizer_updates=updates, skipped_updates=5, ema_updates=completed*404,
        metrics=dict(coco_eval_bbox=[.30]*12), raw_metrics=dict(coco_eval_bbox=[.29]*12))


class PooledLowLrTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.continue_pooled_content_low_lr'),
                             'pooled low-LR continuation entry is missing')
        self.entry = importlib.import_module('tools.continue_pooled_content_low_lr')
        torch.set_num_threads(2)

    def test_complete_source_keeps_separate_raw_ema_and_rejects_incomplete_state(self):
        for completed in (73, 80, 88):
            state = source_state(completed)
            info = self.entry.resume_metadata(state, epochs=8)
            self.assertEqual((info['start_epoch'], info['end_epoch']), (completed, completed+8))
            self.assertEqual(info['optimizer_updates'], completed*404-5)
            self.assertEqual(info['ema_updates'], completed*404)
            self.assertEqual(info['reference_metrics']['raw'], [.29]*12)
            self.assertEqual(info['reference_metrics']['ema'], [.30]*12)
        for missing in ('optimizer', 'scaler', 'lr_scheduler', 'lr_warmup_scheduler'):
            state = source_state()
            del state[missing]
            with self.assertRaises(ValueError): self.entry.resume_metadata(state, epochs=8)
        state = source_state()
        state['aggregation_order'] = 'point'
        with self.assertRaises(ValueError): self.entry.resume_metadata(state, epochs=8)
        state = source_state()
        state['last_epoch'] -= 1
        with self.assertRaises(ValueError): self.entry.resume_metadata(state, epochs=8)

    def optimizer_fixture(self):
        from src.optim.warmup import LinearWarmup
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.AdamW([
            dict(params=[model.weight], lr=1.25e-5), dict(params=[model.bias], lr=2.5e-4)])
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [500])
        warmup = LinearWarmup(scheduler, 500, last_step=499)
        model(torch.ones(1, 1)).sum().backward()
        optimizer.step()
        return model, optimizer, scheduler, warmup

    def test_lr_scaling_preserves_moments_and_progress_and_never_rebounds(self):
        model, optimizer, scheduler, warmup = self.optimizer_fixture()
        before = copy.deepcopy(optimizer.state_dict()['state'])
        progress = scheduler.last_epoch, warmup.last_step
        rates = self.entry.apply_learning_rate_factor(optimizer, scheduler, warmup, .1)
        self.assertEqual(rates, [1.25e-6, 2.5e-5])
        self.entry.assert_same_state(optimizer.state_dict()['state'], before, 'optimizer moments')
        self.assertEqual((scheduler.last_epoch, warmup.last_step), progress)
        for _ in range(2):
            optimizer.zero_grad()
            model(torch.ones(1, 1)).sum().backward()
            optimizer.step()
            warmup.step()
            scheduler.step()
            self.assertEqual([group['lr'] for group in optimizer.param_groups], rates)
        self.assertEqual(scheduler.base_lrs, rates)
        self.assertEqual(warmup.warmup_end_values, rates)
        self.assertEqual({int(item['step']) for item in optimizer.state.values()}, {3})

    def test_eight_continuous_epochs_keep_epoch80_and_source_best_without_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            solver = object.__new__(self.entry.PooledContentContinuation)
            solver.model, solver.optimizer, solver.lr_scheduler, solver.lr_warmup_scheduler = self.optimizer_fixture()
            solver.resume_info = self.entry.resume_metadata(source_state(), epochs=8)
            initial_updates = solver.resume_info['optimizer_updates']
            for state in solver.optimizer.state.values(): state['step'].fill_(initial_updates)
            solver.ema = SimpleNamespace(updates=73*404)
            solver.last_epoch, solver.successful_updates = 72, 0
            solver.output_dir = Path(directory)
            solver.cfg = SimpleNamespace(epochs=81, clip_max_norm=.1, print_freq=100)
            solver.device, solver.criterion, solver.scaler, solver.writer = 'cpu', None, None, None
            solver.source_checkpoint = 'original/best_raw.pth'
            solver.learning_rate_factor = .1
            rates = self.entry.apply_learning_rate_factor(solver.optimizer, solver.lr_scheduler,
                                                         solver.lr_warmup_scheduler, .1)
            seen = []
            class Loader:
                sampler = SimpleNamespace(set_epoch=lambda epoch: None)
                generator = torch.Generator().manual_seed(0)
                def __len__(self): return 404
                def set_epoch(self, epoch): seen.append(epoch)
            solver.train_dataloader = Loader()
            solver.val_dataloader = SimpleNamespace(generator=torch.Generator().manual_seed(1))
            solver.load_resume_state = mock.Mock(side_effect=AssertionError('rollback is forbidden'))
            solver.state_dict = lambda: dict(model=solver.model.state_dict(),
                ema=dict(updates=solver.ema.updates), optimizer=solver.optimizer.state_dict(),
                scaler=dict(scale=128.), lr_scheduler=solver.lr_scheduler.state_dict(),
                lr_warmup_scheduler=solver.lr_warmup_scheduler.state_dict(), last_epoch=solver.last_epoch)
            initial = {key: dict(coco_eval_bbox=[value]*12) for key, value in [('raw', .29), ('ema', .30)]}
            solver.evaluate_components = lambda epoch: {
                key: dict(coco_eval_bbox=[values['coco_eval_bbox'][0]-(epoch-72)*.001]*12)
                for key, values in initial.items()}
            def train(*args, **kwargs):
                epoch = args[5]
                skip = int(epoch == 74)
                for step in range(404):
                    if not (skip and step == 0):
                        solver.optimizer.zero_grad()
                        solver.model(torch.ones(1, 1)).sum().backward()
                        solver.optimizer.step()
                        solver.successful_updates += 1
                    solver.ema.updates += 1
                    solver.lr_warmup_scheduler.step()
                return dict(optimizer_updates=404-skip, optimizer_skipped_steps=skip)
            with mock.patch.object(self.entry, 'train_one_epoch', side_effect=train), \
                    mock.patch.object(torch.distributed, 'barrier'):
                solver.run_epochs(initial, rates)
            self.assertEqual(seen, list(range(73, 81)))
            self.assertEqual(solver.last_epoch, 80)
            self.assertEqual(solver.ema.updates, 81*404)
            solver.load_resume_state.assert_not_called()
            self.assertEqual(len(list(Path(directory).glob('checkpoint_epoch*.pth'))), 8)
            epoch80 = torch.load(Path(directory)/'checkpoint_epoch0080.pth', weights_only=False)
            self.assertEqual(epoch80['completed_epochs'], 80)
            self.assertIn('rng_state_by_rank', epoch80)
            for component in ('raw', 'ema'):
                best = torch.load(Path(directory)/f'best_{component}.pth', weights_only=False)
                self.assertEqual(best['completed_epochs'], 73)
                self.assertEqual(best['continued_epochs'], 0)
            status = json.loads((Path(directory)/'status.json').read_text())
            self.assertEqual(status['status'], 'completed')
            self.assertEqual(status['optimizer_updates'], initial_updates+8*404-1)
            self.assertEqual(status['skipped_updates'], 6)


if __name__ == '__main__':
    unittest.main()
