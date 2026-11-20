"""CPU contract checks for training a fresh frontend on an unchanged G5."""
import importlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn


class ToyG5Frontend(nn.Module):
    def __init__(self, content=True):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3))
        self.encoder = nn.LayerNorm(3)
        self.decoder = nn.Linear(3, 3)
        self.refiner = nn.Linear(3, 3)
        self.frontend = nn.Module()
        self.frontend.projection = nn.Linear(3, 3)
        self.frontend.score = nn.Linear(3, 1)
        if content:
            self.frontend.content_head = nn.Sequential(nn.LayerNorm(3), nn.Linear(3, 3))


def runner():
    return importlib.import_module('tools.train_query_content')


def g5_state(model):
    return {key: value.clone() for key, value in model.state_dict().items()
            if not key.startswith('frontend.')}


class FrozenG5TrainingTests(unittest.TestCase):
    def save(self, payload):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'g5.pth'
        torch.save(payload, path)
        return path

    def test_loads_only_g5_ema_and_keeps_entire_frontend_initialization(self):
        for content in (False, True):
            with self.subTest(content=content):
                source, target = ToyG5Frontend(), ToyG5Frontend(content)
                frontend = {key: value.clone() for key, value in target.state_dict().items()
                            if key.startswith('frontend.')}
                info = runner().load_g5_checkpoint(target, self.save(
                    {'ema': {'module': g5_state(source)}, 'last_epoch': 17}))
                self.assertEqual(info['initialized_new_keys'], sorted(frontend))
                self.assertEqual(info['original_tensors'], len(g5_state(source)))
                self.assertEqual(info['source_epoch'], 17)
                self.assertEqual(info['frontend_initialization'], 'scratch')
                for key, value in {**g5_state(source), **frontend}.items():
                    self.assertTrue(torch.equal(target.state_dict()[key], value), key)

    def test_requires_exact_g5_keys_and_shapes_and_rejects_c(self):
        model = ToyG5Frontend()
        states = []
        missing = g5_state(model)
        del missing['refiner.weight']
        states.append(missing)
        extra = g5_state(model)
        extra['unexpected.weight'] = torch.ones(3)
        states.append(extra)
        shape = g5_state(model)
        shape['decoder.weight'] = torch.ones(1)
        states.append(shape)
        states.append(model.state_dict())
        partial_c = g5_state(model)
        partial_c['frontend.score.weight'] = model.frontend.score.weight.detach()
        states.append(partial_c)
        for state in states:
            with self.subTest(keys=tuple(state)), self.assertRaises(ValueError):
                runner().load_g5_checkpoint(model, self.save({'ema': {'module': state}}))

    def test_requires_ema_module_without_model_fallback(self):
        for payload in ({'model': g5_state(ToyG5Frontend())}, {'ema': {}},
                        {'ema': {'module': None}}, None):
            with self.subTest(payload_type=type(payload)), self.assertRaisesRegex(ValueError, 'ema'):
                runner().load_g5_checkpoint(ToyG5Frontend(), self.save(payload))

    def test_freezes_only_g5_bn_and_preserves_input_gradient_through_decoder(self):
        for content in (False, True):
            with self.subTest(content=content):
                model = ToyG5Frontend(content)
                runner().freeze_g5_model(model)
                runner().set_training_mode(model, frozen=True)
                self.assertTrue(model.training and model.decoder.training and model.frontend.training)
                self.assertFalse(model.backbone[1].training)
                self.assertEqual({key for key, p in model.named_parameters() if p.requires_grad},
                                 {key for key, _ in model.named_parameters() if key.startswith('frontend.')})
                before = runner().snapshot_frozen_g5(model)
                groups = runner().query_optimizer_groups(model)
                self.assertTrue(all(group['lr'] == 1e-3 for group in groups))
                self.assertEqual({id(p) for group in groups for p in group['params']},
                                 {id(p) for p in model.frontend.parameters()})
                features = model.frontend.projection(model.backbone(torch.randn(4, 3)))
                if content:
                    features = model.frontend.content_head(features)
                loss = model.refiner(model.decoder(model.encoder(features))).square().sum()
                loss = loss + model.frontend.score(features).square().sum()
                loss.backward()
                self.assertGreater(float(model.frontend.projection.weight.grad.norm()), 0)
                self.assertIsNone(model.decoder.weight.grad)
                torch.optim.SGD(groups).step()
                for key, value in before.items():
                    self.assertTrue(torch.equal(model.state_dict()[key], value), key)

    def test_frontend_ema_updates_without_rounding_frozen_g5(self):
        model = ToyG5Frontend()
        runner().freeze_g5_model(model)
        before = runner().snapshot_frozen_g5(model)
        ema = runner().FrontendOnlyEMA(model, decay=.999, warmups=0)
        previous = ema.module.frontend.projection.weight.detach().clone()
        with torch.no_grad():
            model.frontend.projection.weight.add_(1.)
        for _ in range(100):
            ema.update(model)
        self.assertEqual(ema.updates, 100)
        self.assertFalse(torch.equal(ema.module.frontend.projection.weight, previous))
        self.assertFalse(ema.module.training)
        self.assertTrue(all(not p.requires_grad for p in ema.module.parameters()))
        runner().assert_frozen_g5_unchanged(model, ema, before)
        self.assertEqual(ema.state_dict()['updates'], 100)
        self.assertEqual(set(ema.state_dict()['module']), set(model.state_dict()))

    def test_frozen_snapshot_checks_regular_and_ema_parameters_and_buffers(self):
        for target in ('model', 'ema'):
            for key in ('decoder.weight', 'backbone.1.running_mean'):
                with self.subTest(target=target, key=key):
                    model = ToyG5Frontend()
                    before = runner().snapshot_frozen_g5(model)
                    ema = runner().FrontendOnlyEMA(model)
                    changed = model if target == 'model' else ema.module
                    with torch.no_grad():
                        changed.state_dict()[key].add_(1)
                    with self.assertRaisesRegex(RuntimeError, key):
                        runner().assert_frozen_g5_unchanged(model, ema, before)

    def test_frontend_joint_requires_five_epochs_batch_sixteen_all_losses(self):
        runner().validate_training_protocol('frontend_joint', 'all', 5, 16)
        for epochs, batch in ((4, 16), (6, 16), (5, 8), (5, 32)):
            with self.subTest(epochs=epochs, batch=batch), self.assertRaises(ValueError):
                runner().validate_training_protocol('frontend_joint', 'all', epochs, batch)
        with self.assertRaisesRegex(ValueError, 'normal_only.*frozen'):
            runner().validate_training_protocol('frontend_joint', 'normal_only', 5, 16)
        runner().validate_training_protocol('paired', 'all', 4, 32)
        with self.assertRaises(ValueError):
            runner().validate_training_protocol('paired', 'all', 5, 32)
        runner().validate_training_protocol('frozen', 'normal_only', 4, 8)

    def test_frontend_joint_cli_rejects_normal_only_before_gpu_setup(self):
        argv = ['train_query_content.py', '--config', 'unused.yml', '--checkpoint', 'unused.pth',
                '--output-dir', 'unused', '--mode', 'frontend_joint',
                '--content-supervision', 'normal_only']
        with mock.patch('sys.argv', argv), self.assertRaisesRegex(ValueError, 'normal_only.*frozen'):
            runner().main()

    def test_joint_records_real_initial_ap_while_old_modes_retain_archived_check(self):
        self.assertTrue(runner().initial_ap_matches_protocol('frontend_joint', .123))
        for mode in ('frozen', 'paired'):
            self.assertTrue(runner().initial_ap_matches_protocol(mode, runner().EXPECTED_AP))
            self.assertFalse(runner().initial_ap_matches_protocol(mode, .123))


if __name__ == '__main__':
    unittest.main()
