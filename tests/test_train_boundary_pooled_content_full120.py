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


class PooledFull120Tests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.train_boundary_pooled_content_full120'),
                             'The fresh pooled full120 entry is missing')
        self.entry = importlib.import_module('tools.train_boundary_pooled_content_full120')
        torch.set_num_threads(2)

    def test_independent_fresh_seeds_keep_original_head_and_zero_outputs(self):
        from tools.query_boundary_content_live import install_boundary_content
        from tools.query_boundary_point_content import BoundaryPointContentReconstruction
        fixture = importlib.util.spec_from_file_location('point_fixture',
            Path(__file__).with_name('test_query_boundary_point_content.py'))
        fixtures = importlib.util.module_from_spec(fixture)
        fixture.loader.exec_module(fixtures)
        original = fixtures.Detector()
        actual = copy.deepcopy(original)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            expected_old = install_boundary_content(original).head
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            expected_new = BoundaryPointContentReconstruction()
        random_state = torch.get_rng_state().clone()
        bridge = self.entry.install_fresh_content_heads(actual)
        self.assertTrue(torch.equal(torch.get_rng_state(), random_state))
        self.assertEqual(bridge.point_head.aggregation_order, 'pooled')
        for actual_head, expected in ((bridge.head, expected_old), (bridge.point_head, expected_new)):
            for key, value in actual_head.state_dict().items():
                self.assertTrue(torch.equal(value, expected.state_dict()[key]), key)
        self.assertEqual(sum(p.numel() for p in bridge.head.parameters()), 75936)
        self.assertEqual(sum(p.numel() for p in bridge.point_head.parameters()), 45312)
        self.assertEqual(bridge.point_head.content_out.count_nonzero().item(), 0)
        self.assertTrue(all(layer.weight.count_nonzero().item() == 0 for layer in bridge.head.content_out))

    def test_combined_localization_probe_keeps_sampler_route_and_both_full_losses(self):
        from tools.final_only_sampling_gradient import FinalOnlySamplingGradient
        raw = nn.Module()
        raw.sampler = nn.Parameter(torch.tensor(1.))
        raw.boundary_content = nn.Module()
        raw.boundary_content.head = nn.Module()
        raw.boundary_content.head.content_out = nn.ModuleList([nn.Linear(1, 1, bias=False) for _ in range(3)])
        raw.boundary_content.point_head = nn.Module()
        raw.boundary_content.point_head.content_out = nn.Parameter(torch.tensor(1.))
        solver = object.__new__(self.entry.PooledFull120Solver)
        solver.model = raw
        solver.scaler = SimpleNamespace(get_scale=lambda: 8.)
        solver.preflight_observe_content = True
        solver.point_inputs = None
        parameters = [layer.weight for layer in raw.boundary_content.head.content_out]
        parameters += [raw.boundary_content.point_head.content_out]
        with FinalOnlySamplingGradient(raw.sampler) as route:
            solver.sampling_route = route
            total_heads = sum(parameter.sum() for parameter in parameters)
            losses = {'loss_bbox': raw.sampler*2 + total_heads*3,
                      'loss_giou': raw.sampler*5 + total_heads*7,
                      'loss_aux': raw.sampler*100 + total_heads*11}
            solver.prepare_sampling_gradient(None, None, losses)
            (sum(losses.values())*8).backward()
            self.assertEqual(raw.sampler.grad.item(), 7*8)
            for parameter in parameters:
                torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 21*8))
            self.assertGreater(solver.preflight_content_localization_norm, 0)
            self.assertGreater(solver.preflight_pooled_localization_norm, 0)
            self.assertEqual(route.replacements, 1)

    def test_declining_ap_never_rolls_back_across_augmentation_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            solver = object.__new__(self.entry.PooledFull120Solver)
            solver.model = nn.Linear(1, 1, bias=False)
            solver.optimizer = torch.optim.AdamW(solver.model.parameters(), lr=.01)
            solver.lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(solver.optimizer, milestones=[500])
            solver.lr_warmup_scheduler = SimpleNamespace(finished=lambda: True)
            solver.ema = SimpleNamespace(updates=0)
            solver.last_epoch, solver.successful_updates = -1, 0
            solver.cfg = SimpleNamespace(epochs=120, clip_max_norm=.1, print_freq=100)
            solver.output_dir = Path(directory)
            solver.device, solver.criterion, solver.scaler, solver.writer = 'cpu', None, None, None
            solver.provenance = {'fresh_initialization': True}
            seen_epochs = []
            class Loader:
                def __init__(self): self.sampler = SimpleNamespace(set_epoch=lambda epoch: None)
                def __len__(self): return 1
                def set_epoch(self, epoch): seen_epochs.append(epoch)
            solver.train_dataloader = Loader()
            solver.load_resume_state = mock.Mock(side_effect=AssertionError('Rollback is forbidden'))
            solver.state_dict = lambda: dict(model=solver.model.state_dict(),
                optimizer=solver.optimizer.state_dict(), last_epoch=solver.last_epoch)
            solver.evaluate_components = lambda epoch: {
                key: {'coco_eval_bbox': [.9-epoch*.001]*12} for key in ('raw', 'ema')}
            def train_step(*args, **kwargs):
                solver.optimizer.zero_grad()
                solver.model(torch.ones(1, 1)).sum().backward()
                solver.optimizer.step()
                solver.successful_updates += 1
                solver.ema.updates += 1
                return {'optimizer_updates': 1, 'optimizer_skipped_steps': 0, 'loss': 1.}
            with mock.patch.object(self.entry, 'train_one_epoch', side_effect=train_step), \
                 mock.patch.object(torch.distributed, 'barrier'):
                solver.run_epochs()
            self.assertEqual(seen_epochs, list(range(120)))
            self.assertEqual(solver.last_epoch, 119)
            self.assertEqual(solver.ema.updates, 120)
            self.assertEqual(int(next(iter(solver.optimizer.state.values()))['step']), 120)
            solver.load_resume_state.assert_not_called()
            last = torch.load(Path(directory)/'last.pth', weights_only=False)
            best = torch.load(Path(directory)/'best_ema.pth', weights_only=False)
            self.assertEqual(last['completed_epochs'], 120)
            self.assertEqual(last['optimizer_updates'], 120)
            self.assertEqual(best['completed_epochs'], 1)


if __name__ == '__main__':
    unittest.main()
