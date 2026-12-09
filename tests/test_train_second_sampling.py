"""A new spatial head must not alter the fixed epoch84 detector state."""
from copy import deepcopy
import importlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from torch import nn


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(2, 2)
        self.bn = nn.BatchNorm1d(2)
        self.second_sampling_head = nn.Module()
        self.second_sampling_head.projection = nn.Linear(384, 48, bias=False)
        nn.init.zeros_(self.second_sampling_head.projection.weight)
        self.second_sampling_enabled = True


class SecondSamplingTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = importlib.import_module('tools.train_second_sampling')

    def source(self, model):
        return dict(epoch=83, metrics={'coco_eval_bbox': [.30216061774931363]*12},
                    ema={'module': {k: v.clone() for k, v in model.state_dict().items()
                                    if not k.startswith('second_sampling_head.')}})

    def test_load_accepts_only_the_new_zero_weight_and_freezes_everything_else(self):
        model = TinyModel()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'best.pth'
            source = self.source(model)
            torch.save(source, path)
            model.base.weight.data.add_(10)
            loaded = self.runner.load_initial_state(model, path)
            self.assertEqual(loaded['source_epoch'], 83)
            self.assertEqual(loaded['initialized_new_keys'], ['second_sampling_head.projection.weight'])
            for name, parameter in model.named_parameters():
                self.assertEqual(parameter.requires_grad, name == self.runner.HEAD_WEIGHT)
            for key, expected in source['ema']['module'].items():
                torch.testing.assert_close(model.state_dict()[key], expected, rtol=0, atol=0)
            for change in ('wrong_epoch', 'missing_old_key', 'nonzero_new_weight'):
                bad = deepcopy(source)
                model.second_sampling_head.projection.weight.data.zero_()
                if change == 'wrong_epoch': bad['epoch'] = 104
                elif change == 'missing_old_key': bad['ema']['module'].pop('base.weight')
                else: model.second_sampling_head.projection.weight.data.fill_(1)
                torch.save(bad, path)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    self.runner.load_initial_state(model, path)

    def test_training_mode_keeps_bn_buffers_fixed_and_old_parameters_frozen(self):
        model = TinyModel()
        self.runner.freeze_existing(model)
        reference = self.runner.snapshot_base(model)
        self.runner.set_head_training_mode(model)
        self.assertTrue(model.training)
        self.assertTrue(model.second_sampling_head.training)
        self.assertFalse(model.bn.training)
        model.bn(torch.randn(4, 2))
        self.runner.assert_base_unchanged(model, reference)
        self.assertFalse(model.base.weight.requires_grad)

    def test_ema_only_averages_new_weight_and_preserves_base_bitwise(self):
        model = TinyModel()
        self.runner.freeze_existing(model)
        reference = self.runner.snapshot_base(model)
        ema = self.runner.SecondHeadEMA(model, decay=.99)
        model.second_sampling_head.projection.weight.data.fill_(2)
        ema.update(model)
        torch.testing.assert_close(ema.module.second_sampling_head.projection.weight,
                                  torch.full((48, 384), .02))
        self.runner.assert_base_unchanged(ema.module, reference)
        self.assertEqual(ema.updates, 1)
        self.assertTrue(all(not p.requires_grad for p in ema.module.parameters()))
        model.bn.running_mean.add_(1)
        with self.assertRaisesRegex(RuntimeError, 'bn.running_mean'):
            self.runner.assert_base_unchanged(model, reference)

    def test_eval_restores_flags_and_branch_even_after_failure(self):
        model = TinyModel()
        self.runner.freeze_existing(model)
        flags = [p.requires_grad for p in model.parameters()]
        def evaluate(module, *args, **kwargs):
            self.assertFalse(module.second_sampling_enabled)
            self.assertTrue(all(not p.requires_grad for p in module.parameters()))
            raise RuntimeError('eval failure')
        with mock.patch.object(self.runner, 'evaluate', side_effect=evaluate):
            with self.assertRaisesRegex(RuntimeError, 'eval failure'):
                self.runner.evaluate_model(model, None, None, None, None, 'cpu', 0, enabled=False)
        self.assertTrue(model.second_sampling_enabled)
        self.assertEqual([p.requires_grad for p in model.parameters()], flags)

    def test_ema_updates_only_when_optimizer_really_steps(self):
        model = TinyModel()
        self.runner.freeze_existing(model)
        optimizer = torch.optim.SGD([model.second_sampling_head.projection.weight], lr=.1)
        ema = self.runner.SecondHeadEMA(model)
        class Scaler:
            def __init__(self, update): self.update_optimizer = update
            def step(self, opt):
                if self.update_optimizer: opt.step()
            def update(self): pass
        model.second_sampling_head.projection.weight.grad = torch.ones((48, 384))
        self.assertFalse(self.runner.step_optimizer(Scaler(False), optimizer, ema, model))
        self.assertEqual(ema.updates, 0)
        self.assertTrue(self.runner.step_optimizer(Scaler(True), optimizer, ema, model))
        self.assertEqual(ema.updates, 1)
        self.assertLess(model.second_sampling_head.projection.weight.mean(), 0)

    def test_saved_state_contains_raw_ema_metrics_and_new_training_budget(self):
        model = TinyModel()
        self.runner.freeze_existing(model)
        optimizer = torch.optim.AdamW([model.second_sampling_head.projection.weight], lr=1e-4)
        ema = self.runner.SecondHeadEMA(model)
        scaler = SimpleNamespace(state_dict=lambda: {'scale':256.})
        raw, ema_metrics = {'coco_eval_bbox':[.31]*12}, {'coco_eval_bbox':[.305]*12}
        state = self.runner.checkpoint_state(model, ema, optimizer, scaler, 3, raw, ema_metrics,
                                            {'checkpoint':'/source/best.pth','source_epoch':83}, 1616, 0)
        self.assertEqual((state['epoch'], state['completed_epochs'],state['source_epoch']), (3,4,83))
        self.assertEqual(state['metrics'], ema_metrics)
        self.assertEqual(state['raw_metrics'], raw)
        self.assertEqual(state['optimizer_updates'], 1616)
        for key in ('model','ema','optimizer','scaler'): self.assertIn(key,state)


if __name__ == '__main__':
    unittest.main()
