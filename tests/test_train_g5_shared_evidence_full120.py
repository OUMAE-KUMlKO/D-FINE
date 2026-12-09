import copy
import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

import torch
from torch import nn


class SharedFull120Tests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.train_g5_shared_evidence_full120'),
                             'The approved shared G5 full120 runner is missing')
        self.entry = importlib.import_module('tools.train_g5_shared_evidence_full120')
        torch.set_num_threads(2)

    def test_late_cosine_boundaries_and_monotonicity(self):
        values = [self.entry.learning_rate_factor(epoch) for epoch in range(121)]
        self.assertEqual(values[:73], [1.] * 73)
        self.assertAlmostEqual(values[96], .55)
        self.assertAlmostEqual(values[120], .1)
        self.assertTrue(all(first >= second for first, second in zip(values, values[1:])))

    def test_initial_prediction_comparisons_identify_each_pair_and_difference(self):
        baseline = {'pred_boxes': torch.tensor([1., 2.]), 'pred_logits': torch.tensor([3., 4.])}
        shared = {key: value.clone() for key, value in baseline.items()}
        off = {key: value.clone() for key, value in baseline.items()}
        ema = {key: value.clone() for key, value in baseline.items()}
        ema['pred_logits'][0] += .25
        self.assertTrue(hasattr(self.entry, 'initial_prediction_comparisons'),
                        'Preflight must report baseline/shared, content ON/OFF and raw/EMA separately')
        report = self.entry.initial_prediction_comparisons(baseline, shared, off, ema)
        self.assertTrue(report['baseline_shared']['pred_boxes']['exact'])
        self.assertTrue(report['content_on_off']['pred_logits']['exact'])
        self.assertTrue(report['raw_ema']['pred_boxes']['exact'])
        self.assertFalse(report['raw_ema']['pred_logits']['exact'])
        self.assertEqual(report['raw_ema']['pred_logits']['max_abs_diff'], .25)

    def test_preflight_inference_restores_mixed_parameter_flags_after_failure(self):
        model = nn.Linear(2, 2)
        model.bias.requires_grad_(False)
        self.assertTrue(hasattr(self.entry, 'evaluation_parameters'),
                        'Raw preflight must match the parameter inference mode used by EMA')
        with self.assertRaisesRegex(RuntimeError, 'probe failure'):
            with self.entry.evaluation_parameters(model):
                self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
                raise RuntimeError('probe failure')
        self.assertTrue(model.weight.requires_grad)
        self.assertFalse(model.bias.requires_grad)

    def test_scheduler_preserves_native_warmup_and_restores_exactly(self):
        from src.optim.warmup import LinearWarmup
        def setup():
            optimizer = torch.optim.AdamW([
                {'params': [nn.Parameter(torch.ones(1))], 'lr': 1.25e-5},
                {'params': [nn.Parameter(torch.ones(1))], 'lr': 2.5e-4}])
            old = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[500])
            warmup = LinearWarmup(old, 500)
            cfg = SimpleNamespace(_lr_scheduler=old)
            before = [group['lr'] for group in optimizer.param_groups]
            scheduler = self.entry.install_late_cosine_scheduler(optimizer, warmup, cfg)
            self.assertEqual(before, [group['lr'] for group in optimizer.param_groups])
            self.assertEqual(warmup.warmup_end_values, [1.25e-5, 2.5e-4])
            self.assertIs(warmup.lr_scheduler, scheduler)
            self.assertIs(cfg._lr_scheduler, scheduler)
            return optimizer, scheduler, warmup
        optimizer, scheduler, warmup = setup()
        for _ in range(500):
            optimizer.step()
            warmup.step()
        for _ in range(96):
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(optimizer.param_groups[1]['lr'], 2.5e-4 * .55)
        restored_optimizer, restored_scheduler, restored_warmup = setup()
        restored_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        restored_scheduler.load_state_dict(copy.deepcopy(scheduler.state_dict()))
        restored_warmup.load_state_dict(copy.deepcopy(warmup.state_dict()))
        for _ in range(24):
            for opt, sched in ((optimizer, scheduler), (restored_optimizer, restored_scheduler)):
                opt.step()
                sched.step()
        self.assertEqual([group['lr'] for group in optimizer.param_groups],
                         [group['lr'] for group in restored_optimizer.param_groups])
        self.assertAlmostEqual(optimizer.param_groups[1]['lr'], 2.5e-5)

    def test_only_later_g5_encoders_are_frozen(self):
        model = nn.Module()
        model.backbone = nn.Linear(2, 2)
        model.backbone.bias.requires_grad_(False)
        model.refiner = nn.Module()
        model.refiner.heads = nn.ModuleList([nn.Module() for _ in range(6)])
        for head in model.refiner.heads:
            for name in ('projection', 'strip_encoder', 'edge_fusion', 'query_projection', 'score_head'):
                setattr(head, name, nn.Linear(2, 2))
        before = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
        count = self.entry.freeze_unused_encoders(model)
        self.assertEqual(count, 5 * 3 * 6)
        self.assertFalse(model.checkpoint_strips)
        for name, parameter in model.named_parameters():
            frozen = name.startswith('refiner.heads.') and int(name.split('.')[2]) > 0 \
                and name.split('.')[3] in ('projection', 'strip_encoder', 'edge_fusion')
            self.assertEqual(parameter.requires_grad, False if frozen else before[name], name)

    def test_epoch_clock_advances_during_unfinished_warmup_without_changing_lr(self):
        from src.optim.warmup import LinearWarmup
        optimizer = torch.optim.AdamW([nn.Parameter(torch.ones(1))], lr=2.5e-4)
        old = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[500])
        warmup = LinearWarmup(old, 500)
        scheduler = self.entry.install_late_cosine_scheduler(optimizer, warmup, SimpleNamespace())
        for _ in range(404):
            optimizer.step()
            warmup.step()
        before = optimizer.param_groups[0]['lr']
        self.entry.advance_epoch_scheduler(scheduler, warmup)
        self.assertEqual(scheduler.last_epoch, 1)
        self.assertEqual(optimizer.param_groups[0]['lr'], before)
        self.assertEqual(scheduler.get_last_lr(), [before])
        for _ in range(404):
            optimizer.step()
            warmup.step()
        self.entry.advance_epoch_scheduler(scheduler, warmup)
        self.assertEqual(scheduler.last_epoch, 2)
        self.assertEqual(optimizer.param_groups[0]['lr'], 2.5e-4)

    def test_declining_metrics_save_every_epoch_without_rollback(self):
        with tempfile.TemporaryDirectory() as directory:
            solver = object.__new__(self.entry.SharedEvidenceFull120Solver)
            solver.model = nn.Linear(1, 1, bias=False)
            solver.optimizer = torch.optim.AdamW(solver.model.parameters(), lr=.01)
            solver.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                solver.optimizer, self.entry.learning_rate_factor)
            solver.lr_warmup_scheduler = SimpleNamespace(finished=lambda: True)
            solver.ema = SimpleNamespace(updates=0)
            solver.last_epoch, solver.successful_updates = -1, 0
            solver.cfg = SimpleNamespace(epochs=120, clip_max_norm=.1, print_freq=100)
            solver.output_dir, solver.device = Path(directory), 'cpu'
            solver.criterion = solver.scaler = solver.writer = None
            solver.provenance = {'optimization_steps': 0}
            epochs = []
            class Loader:
                generator = torch.Generator().manual_seed(0)
                sampler = SimpleNamespace(set_epoch=lambda epoch: None)
                def __len__(self): return 1
                def set_epoch(self, epoch): epochs.append(epoch)
            solver.train_dataloader, solver.val_dataloader = Loader(), Loader()
            solver.load_resume_state = mock.Mock(side_effect=AssertionError('Rollback forbidden'))
            solver.state_dict = lambda: dict(model=solver.model.state_dict(),
                optimizer=solver.optimizer.state_dict(), lr_scheduler=solver.lr_scheduler.state_dict(),
                last_epoch=solver.last_epoch)
            solver.evaluate_components = lambda epoch: {
                name: {'coco_eval_bbox': [.9 - epoch * .001] * 12} for name in ('raw', 'ema')}
            def train_step(*args, **kwargs):
                solver.optimizer.zero_grad()
                solver.model(torch.ones(1, 1)).sum().backward()
                solver.optimizer.step()
                solver.successful_updates += 1
                solver.ema.updates += 1
                return {'optimizer_updates': 1, 'optimizer_skipped_steps': 0}
            with mock.patch.object(self.entry, 'train_one_epoch', side_effect=train_step), \
                 mock.patch.object(self.entry, 'G5CacheDiagnostic'), \
                 mock.patch.object(self.entry, 'validate_cache_counts', return_value={}), \
                 mock.patch.object(torch.distributed, 'barrier'):
                solver.run_epochs()
            self.assertEqual(epochs, list(range(120)))
            solver.load_resume_state.assert_not_called()
            self.assertEqual(len(list(Path(directory).glob('epoch_*.pth'))), 120)
            last = torch.load(Path(directory) / 'last.pth', weights_only=False)
            best = torch.load(Path(directory) / 'best_ema.pth', weights_only=False)
            self.assertEqual(last['completed_epochs'], 120)
            self.assertEqual(last['last_epoch'], 119)
            self.assertEqual(last['optimizer_updates'], 120)
            self.assertEqual(best['completed_epochs'], 1)
            self.assertEqual(last['cache_mode'], 'shared_evidence')
            self.assertEqual(len(last['rank_rng']), 1)
            self.assertIn('train_loader_generator', last['rank_rng'][0])
            self.assertAlmostEqual(last['learning_rates'][0], .001)


if __name__ == '__main__':
    unittest.main()
