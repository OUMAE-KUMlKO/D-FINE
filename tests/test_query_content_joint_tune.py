"""CPU checks for continuing each trained frontend and the trainable G5 together."""
import importlib
import inspect
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

import torch
from torch import nn


def runner():
    return importlib.import_module('tools.train_query_content')


class TrainedDetector(nn.Module):
    def __init__(self, content=True):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 3))
        self.backbone[0].requires_grad_(False)
        self.encoder = nn.Linear(3, 3)
        self.decoder = nn.Linear(3, 3)
        self.refiner = nn.Linear(3, 3)
        self.frontend = nn.Module()
        self.frontend.projection = nn.Linear(3, 3)
        self.frontend.content_head = nn.Linear(3, 3) if content else None
        for parameter in self.parameters():
            nn.init.constant_(parameter, .1)
        self.previous = None
        self.detach_encoder = False

    def forward(self, samples, targets=None):
        if self.previous is not None:
            assert self.previous() is None, 'previous output graph remains live'
        features = self.encoder(self.backbone(samples))
        if self.detach_encoder:
            features = features.detach()
        features = self.frontend.projection(features)
        if self.frontend.content_head is not None:
            features = features + self.frontend.content_head(features)
        output = self.refiner(self.decoder(features))
        self.previous = weakref.ref(output)
        return output


class QuadraticLoss(nn.Module):
    def forward(self, output, targets, **kwargs):
        return {'loss_normal': output.square().mean(), 'loss_dn': output.sum() / 10}


class JointTuneTests(unittest.TestCase):
    def save(self, payload):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'trained.pth'
        torch.save(payload, path)
        return path

    def load_joint(self, model, payload):
        self.assertTrue(hasattr(runner(), 'load_joint_checkpoint'),
                        'trained continuation must have a complete EMA loading path')
        return runner().load_joint_checkpoint(model, self.save(payload))

    def test_full_trained_ema_including_content_keeps_native_trainability(self):
        for content in (False, True):
            with self.subTest(content=content):
                source, target = TrainedDetector(content), TrainedDetector(content)
                with torch.no_grad():
                    for index, parameter in enumerate(source.parameters()):
                        parameter.add_(index + .25)
                native_flags = {key: parameter.requires_grad
                                for key, parameter in target.named_parameters()}
                expected_metrics = {'coco_eval_bbox': [.31 + i / 100 for i in range(12)]}
                info = self.load_joint(target, {'ema': {'module': source.state_dict()},
                                               'metrics': expected_metrics, 'epoch': 4})
                self.assertEqual(info['expected_metrics'], expected_metrics)
                self.assertTrue(info['strict_load'])
                self.assertEqual(info['component'], 'ema.module')
                self.assertEqual(info['frontend_initialization'], 'trained_ema')
                for key, value in source.state_dict().items():
                    torch.testing.assert_close(target.state_dict()[key], value, rtol=0, atol=0)
                self.assertEqual({key: parameter.requires_grad
                                  for key, parameter in target.named_parameters()}, native_flags)

    def test_rejects_missing_old_frontend_content_and_non_ema_checkpoint(self):
        source = TrainedDetector()
        for key in ('backbone.1.weight', 'frontend.projection.weight',
                    'frontend.content_head.weight'):
            with self.subTest(missing=key):
                state = dict(source.state_dict())
                del state[key]
                with self.assertRaises((RuntimeError, ValueError)):
                    self.load_joint(TrainedDetector(), {'ema': {'module': state},
                                                      'metrics': {'coco_eval_bbox': [.4] * 12}})
        for payload in ({'model': source.state_dict()}, {'ema': {'module': None}}):
            with self.assertRaises(ValueError):
                self.load_joint(TrainedDetector(), payload)

    def test_rejects_missing_short_and_nonfinite_own_checkpoint_metrics(self):
        for values in (None, [.4] * 11, [.4] * 11 + [float('nan')],
                       [.4] * 11 + [float('inf')]):
            payload = {'ema': {'module': TrainedDetector().state_dict()}}
            if values is not None:
                payload['metrics'] = {'coco_eval_bbox': values}
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.load_joint(TrainedDetector(), payload)

    def test_joint_modes_require_four_epochs_batch_sixteen_and_all_supervision(self):
        for mode in ('joint_tune', 'joint_capacity'):
            runner().validate_training_protocol(mode, 'all', 4, 16)
            for epochs, batch, supervision in ((5, 16, 'all'), (3, 16, 'all'),
                                               (4, 8, 'all'), (4, 32, 'all'),
                                               (4, 16, 'normal_only')):
                with self.subTest(mode=mode, epochs=epochs, batch=batch), self.assertRaises(ValueError):
                    runner().validate_training_protocol(mode, supervision, epochs, batch)

    def test_joint_cli_rejects_normal_only_before_distributed_setup(self):
        for mode in ('joint_tune', 'joint_capacity'):
            argv = ['train_query_content.py', '--config', 'unused.yml', '--checkpoint',
                    'unused.pth', '--output-dir', 'unused', '--mode', mode,
                    '--content-supervision', 'normal_only']
            with self.subTest(mode=mode), mock.patch('sys.argv', argv):
                with self.assertRaisesRegex(ValueError, 'normal_only.*frozen'):
                    runner().main()

    def test_initial_reproduction_compares_every_own_metric_with_tolerance(self):
        self.assertTrue(hasattr(runner(), 'initial_metrics_match_checkpoint'))
        compare = runner().initial_metrics_match_checkpoint
        for ap in (.31, .42):
            expected = {'coco_eval_bbox': [ap] + [.5] * 11}
            actual = {'coco_eval_bbox': [ap + 5e-6] + [.5] * 11}
            self.assertTrue(compare(actual, expected))
            actual['coco_eval_bbox'][11] += 2e-5
            self.assertFalse(compare(actual, expected), 'matching AP must not hide an AR mismatch')
        for values in ([.4] * 11, [.4] * 11 + [float('nan')]):
            with self.assertRaises(ValueError):
                compare({'coco_eval_bbox': values}, {'coco_eval_bbox': [.4] * 12})

    def capacity(self, model, *, zero_lr=False, frontend_ema=False):
        self.assertIn('diagnostics', inspect.signature(runner().capacity_train_steps).parameters)
        from src.optim.ema import ModelEMA
        groups = runner().query_optimizer_groups(model)
        if zero_lr:
            for group in groups:
                group['lr'] = 0
        optimizer = torch.optim.AdamW(groups)
        ema = (runner().FrontendOnlyEMA(model) if frontend_ema else
               ModelEMA(model, decay=.999, warmups=0))
        result = runner().capacity_train_steps(
            model, model, QuadraticLoss(), [(torch.ones(2, 3), [])] * 3, optimizer,
            torch.cuda.amp.GradScaler(enabled=False), ema, torch.device('cpu'), diagnostics=True)
        return result, optimizer, ema

    def test_capacity_proves_real_gradients_updates_and_full_ema_for_both_groups(self):
        for content in (False, True):
            with self.subTest(content=content):
                model = TrainedDetector(content)
                frozen_stem = model.backbone[0].weight.detach().clone()
                result, optimizer, ema = self.capacity(model)
                self.assertEqual(result['optimizer_updates'], 2)
                self.assertEqual(result['ema_updates'], 2)
                self.assertEqual(len(result['module_diagnostics']), 2)
                expected = {'backbone', 'encoder', 'decoder', 'refiner', 'frontend'}
                if content:
                    expected.add('content_head')
                for step in result['module_diagnostics']:
                    self.assertEqual(set(step), expected)
                    for family, evidence in step.items():
                        self.assertGreater(evidence['gradient_max_abs'], 0, family)
                        self.assertGreater(evidence['parameter_max_abs_change'], 0, family)
                        self.assertGreater(evidence['ema_max_abs_change'], 0, family)
                self.assertTrue(all(int(state['step']) == 2 for state in optimizer.state.values()))
                self.assertEqual(ema.decay, .999)
                self.assertEqual(ema.warmups, 0)
                self.assertTrue(torch.equal(frozen_stem, model.backbone[0].weight))
                self.assertFalse(model.backbone[0].weight.requires_grad)
                self.assertIsNone(model.previous())

    def test_capacity_rejects_disconnected_core_zero_updates_and_frontend_only_ema(self):
        disconnected = TrainedDetector()
        disconnected.detach_encoder = True
        for model, kwargs, message in ((disconnected, {}, 'gradient'),
                                        (TrainedDetector(), {'zero_lr': True}, 'parameter'),
                                        (TrainedDetector(), {'frontend_ema': True}, 'EMA')):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(RuntimeError, message):
                self.capacity(model, **kwargs)


if __name__ == '__main__':
    unittest.main()
