"""Only the zero-start tangent-detail projection may change the sampling84 detector."""
from copy import deepcopy
import importlib
import importlib.util
from pathlib import Path
import sys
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
        self.first_sampling_head = nn.Module()
        self.first_sampling_head.projection = nn.Linear(32, 48, bias=False)
        self.first_sampling_head.query_projection = None
        self.first_sampling_head.tangent_projection = nn.Linear(1152, 48, bias=False)
        nn.init.zeros_(self.first_sampling_head.tangent_projection.weight)
        self.first_sampling_head.tangent_enabled = True
        self.first_weight_enabled = False
        self.first_sampling_enabled = True
        self.second_sampling_enabled = False


class TangentSamplingTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = importlib.import_module('tools.train_tangent_sampling')

    def source(self, model):
        return dict(epoch=83, metrics={'coco_eval_bbox': [.30216061774931363]*12},
                    ema={'module': {k: v.clone() for k, v in model.state_dict().items()
                                    if k != self.runner.HEAD_WEIGHT}})

    def test_frozen_source_root_still_accepts_original_checkpoint_path(self):
        checkpoint = Path('/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/'
                          'g5_sampling_v256_continue40_20261127_r1/sampling/results/best.pth')
        with tempfile.TemporaryDirectory() as directory:
            frozen_root = Path(directory)/'source'
            entry = frozen_root/'tools/train_tangent_sampling.py'
            entry.parent.mkdir(parents=True)
            entry.write_text(Path(self.runner.__file__).read_text())
            spec = importlib.util.spec_from_file_location('frozen_tangent_training', entry)
            frozen = importlib.util.module_from_spec(spec)
            with mock.patch.object(sys, 'path', list(sys.path)):
                spec.loader.exec_module(frozen)
            self.assertEqual(frozen.ROOT, frozen_root)
            # Reaching config construction proves the frozen entry accepted the source path.
            with mock.patch('src.core.YAMLConfig', side_effect=RuntimeError('config reached')):
                with self.assertRaisesRegex(RuntimeError, 'config reached'):
                    frozen.build_model('unused.yml', checkpoint)

    def test_load_accepts_only_new_zero_weight_and_freezes_original_spatial_head(self):
        model = TinyModel()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'best.pth'
            source = self.source(model)
            torch.save(source, path)
            model.first_sampling_head.projection.weight.data.add_(10)
            loaded = self.runner.load_initial_state(model, path)
            self.assertEqual(loaded['source_epoch'], 83)
            self.assertEqual(loaded['trainable_parameters'], 55296)
            self.assertEqual(loaded['initialized_new_keys'], [self.runner.HEAD_WEIGHT])
            for name, parameter in model.named_parameters():
                self.assertEqual(parameter.requires_grad, name == self.runner.HEAD_WEIGHT)
            for key, expected in source['ema']['module'].items():
                torch.testing.assert_close(model.state_dict()[key], expected, rtol=0, atol=0)
            for change in ('wrong_epoch', 'missing_old_head', 'new_weight_in_source',
                           'wrong_old_dtype', 'wrong_old_shape', 'nonzero_new_weight'):
                bad = deepcopy(source)
                model.first_sampling_head.tangent_projection.weight.data.zero_()
                if change == 'wrong_epoch': bad['epoch'] = 84
                elif change == 'missing_old_head':
                    bad['ema']['module'].pop('first_sampling_head.projection.weight')
                elif change == 'new_weight_in_source':
                    bad['ema']['module'][self.runner.HEAD_WEIGHT] = torch.zeros(48, 1152)
                elif change == 'wrong_old_dtype':
                    bad['ema']['module']['base.weight'] = bad['ema']['module']['base.weight'].double()
                elif change == 'wrong_old_shape':
                    bad['ema']['module']['base.weight'] = torch.zeros(3, 2)
                else: model.first_sampling_head.tangent_projection.weight.data.fill_(1)
                torch.save(bad, path)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    self.runner.load_initial_state(model, path)

    def test_training_mode_keeps_bn_buffers_and_original_head_fixed(self):
        model = TinyModel()
        self.runner.freeze_existing(model)
        reference = self.runner.snapshot_base(model)
        self.assertIn('first_sampling_head.projection.weight', reference)
        self.runner.set_head_training_mode(model)
        self.assertTrue(model.training)
        self.assertTrue(model.first_sampling_head.training)
        self.assertFalse(model.bn.training)
        model.bn(torch.randn(4, 2))
        self.runner.assert_base_unchanged(model, reference)
        self.assertFalse(model.first_sampling_head.projection.weight.requires_grad)

    def test_ema_only_averages_tangent_weight_and_audits_old_spatial_weight(self):
        model = TinyModel()
        self.runner.freeze_existing(model)
        reference = self.runner.snapshot_base(model)
        ema = self.runner.TangentHeadEMA(model, decay=.99)
        model.first_sampling_head.tangent_projection.weight.data.fill_(2)
        ema.update(model)
        torch.testing.assert_close(ema.module.first_sampling_head.tangent_projection.weight,
                                   torch.full((48, 1152), .02))
        self.runner.assert_base_unchanged(ema.module, reference)
        self.assertEqual(ema.updates, 1)
        self.assertEqual(ema.state_dict()['averaged_keys'], [self.runner.HEAD_WEIGHT])
        self.assertTrue(all(not p.requires_grad for p in ema.module.parameters()))
        for key in ('first_sampling_head.projection.weight', 'bn.running_mean'):
            model.state_dict()[key].add_(1)
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, key):
                self.runner.assert_base_unchanged(model, reference)
            model.state_dict()[key].copy_(reference[key])

    def test_eval_disables_only_tangent_and_restores_flags_even_after_failure(self):
        model = TinyModel()
        self.runner.freeze_existing(model)
        flags = [p.requires_grad for p in model.parameters()]
        expected = {'coco_eval_bbox': [.3]*12}
        for enabled, fails in ((False, True), (True, True), (False, False)):
            def evaluate(module, *args, **kwargs):
                self.assertTrue(module.first_sampling_enabled)
                self.assertFalse(module.second_sampling_enabled)
                self.assertFalse(module.first_weight_enabled)
                self.assertEqual(module.first_sampling_head.tangent_enabled, enabled)
                self.assertTrue(all(not p.requires_grad for p in module.parameters()))
                if fails:
                    raise RuntimeError('eval failure')
                return expected, None
            with mock.patch.object(self.runner, 'evaluate', side_effect=evaluate):
                if fails:
                    with self.assertRaisesRegex(RuntimeError, 'eval failure'):
                        self.runner.evaluate_model(model, None, None, None, None, 'cpu', 0,
                                                   enabled=enabled)
                else:
                    result = self.runner.evaluate_model(model, None, None, None, None, 'cpu', 0,
                                                        enabled=enabled)
                    self.assertEqual(result, expected)
            self.assertTrue(model.first_sampling_head.tangent_enabled)
            self.assertEqual([p.requires_grad for p in model.parameters()], flags)

    def test_amp_skip_counts_actual_steps_even_when_scale_is_unchanged(self):
        model = TinyModel()
        self.runner.freeze_existing(model)
        weight = model.first_sampling_head.tangent_projection.weight
        optimizer = torch.optim.SGD([weight], lr=.1)
        ema = self.runner.TangentHeadEMA(model)
        class Scaler:
            def __init__(self, should_step): self.should_step = should_step
            def step(self, opt):
                if self.should_step: opt.step()
            def update(self): pass
            def get_scale(self): return 256.
        for should_step in (False, True):
            optimizer.zero_grad(set_to_none=True)
            weight.sum().backward()
            self.assertEqual(self.runner.step_optimizer(Scaler(should_step), optimizer, ema, model),
                             should_step)
            self.assertEqual(ema.updates, int(should_step))
        self.assertLess(weight.mean(), 0)

    def test_forty_epoch_protocol_and_saved_raw_ema_metrics(self):
        cfg = SimpleNamespace(epochs=40, yaml_cfg={
            'train_dataloader': {'total_batch_size':16, 'collate_fn': {'stop_epoch':72},
                'dataset': {'transforms': {'policy': {'epoch':72}}}},
            'val_dataloader': {'total_batch_size':32}})
        self.runner.validate_training_protocol(cfg)
        for epochs in (4, 39, 41):
            cfg.epochs = epochs
            with self.assertRaises(ValueError): self.runner.validate_training_protocol(cfg)
        model = TinyModel()
        self.runner.freeze_existing(model)
        optimizer = torch.optim.AdamW([model.first_sampling_head.tangent_projection.weight], lr=1e-4)
        ema = self.runner.TangentHeadEMA(model)
        scaler = SimpleNamespace(state_dict=lambda: {'scale':256.})
        raw, ema_metrics = {'coco_eval_bbox':[.31]*12}, {'coco_eval_bbox':[.305]*12}
        state = self.runner.checkpoint_state(model, ema, optimizer, scaler, 39, raw, ema_metrics,
                                            {'checkpoint':'/source/best.pth','source_epoch':83}, 16159, 1)
        self.assertEqual((state['epoch'], state['completed_epochs'], state['source_epoch']), (39,40,83))
        self.assertEqual(state['nominal_completed_epochs'], 124)
        self.assertEqual(state['trainable_keys'], [self.runner.HEAD_WEIGHT])
        self.assertEqual(state['metrics'], ema_metrics)
        self.assertEqual(state['raw_metrics'], raw)
        self.assertEqual((state['optimizer_updates'], state['skipped_updates']), (16159,1))
        self.assertEqual(state['lr_schedule']['kind'], 'cosine_by_epoch')
        self.assertEqual(state['lr_schedule']['epochs'], 40)
        self.assertEqual(state['lr_schedule']['completed_epochs'], 40)

    def test_epoch_cosine_schedule_reaches_both_endpoints_independent_of_amp_skips(self):
        rates = [self.runner.epoch_learning_rate(epoch) for epoch in range(40)]
        self.assertAlmostEqual(rates[0], 1e-4, places=15)
        self.assertAlmostEqual(rates[-1], 1e-5, places=15)
        self.assertTrue(all(a > b for a, b in zip(rates, rates[1:])))
        self.assertAlmostEqual(rates[19] + rates[20], 1.1e-4, places=15)
        for invalid_epoch in (-1, 40):
            with self.assertRaises(ValueError):
                self.runner.epoch_learning_rate(invalid_epoch)

    def test_reference_validation_checks_all_twelve_metrics(self):
        expected = {'coco_eval_bbox':[.3]*12}
        self.runner.reference_deviations(expected, expected)
        actual = deepcopy(expected)
        actual['coco_eval_bbox'][11] += 1e-12
        deviations = self.runner.reference_deviations(actual, expected)
        self.assertGreater(deviations[11], 0)
        actual['coco_eval_bbox'][11] += 1e-3
        with self.assertRaises(RuntimeError):
            self.runner.reference_deviations(actual, expected)


if __name__ == '__main__':
    unittest.main()
