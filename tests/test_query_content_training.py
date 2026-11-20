"""Small CPU checks for the C query-content continuation contract."""
import importlib
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

import torch
from torch import nn


class ToyC(nn.Module):
    def __init__(self, content=True):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3))
        self.encoder = nn.LayerNorm(3)
        self.decoder = nn.Linear(3, 3)
        self.refiner = nn.Linear(3, 3)
        self.frontend = nn.Module()
        self.frontend.score = nn.Linear(3, 1)
        if content:
            self.frontend.content_head = nn.Sequential(nn.LayerNorm(3), nn.Linear(3, 3))


def runner():
    return importlib.import_module('tools.train_query_content')


def save_c(tmp_path, state):
    path = tmp_path / 'c.pth'
    torch.save({'ema': {'module': state}, 'last_epoch': 36}, path)
    return path


def check_complete_c_load_allows_only_missing_content_head(tmp_path):
    old, new = ToyC(False), ToyC()
    info = runner().load_c_checkpoint(new, save_c(tmp_path, old.state_dict()))
    assert set(info['initialized_new_keys']) == {
        key for key in new.state_dict() if key.startswith('frontend.content_head.')}
    for key, value in old.state_dict().items():
        torch.testing.assert_close(new.state_dict()[key], value, rtol=0, atol=0)
    runner().load_c_checkpoint(ToyC(False), save_c(tmp_path, old.state_dict()))


def check_missing_old_c_tensor_is_rejected(tmp_path, missing):
    state = ToyC(False).state_dict()
    del state[missing]
    with unittest.TestCase().assertRaises(ValueError):
        runner().load_c_checkpoint(ToyC(), save_c(tmp_path, state))


def check_non_c_and_existing_content_checkpoints_are_rejected(tmp_path):
    state = {key: value for key, value in ToyC(False).state_dict().items()
             if not key.startswith('frontend.')}
    with unittest.TestCase().assertRaises(ValueError):
        runner().load_c_checkpoint(ToyC(), save_c(tmp_path, state))
    with unittest.TestCase().assertRaises(ValueError):
        runner().load_c_checkpoint(ToyC(), save_c(tmp_path, ToyC().state_dict()))


def check_freeze_keeps_decoder_train_and_bn_buffers_unchanged():
    model = ToyC()
    runner().freeze_c_model(model)
    runner().set_training_mode(model, frozen=True)
    assert model.training and model.decoder.training and model.frontend.content_head.training
    assert not model.backbone[1].training
    assert {key for key, p in model.named_parameters() if p.requires_grad} == {
        key for key, _ in model.named_parameters() if key.startswith('frontend.content_head.')}
    previous = {key: value.clone() for key, value in model.state_dict().items()
                if not key.startswith('frontend.content_head.')}
    optimizer = torch.optim.SGD(model.frontend.content_head.parameters(), lr=.01)
    features = model.backbone(torch.randn(4, 3))
    model.decoder(model.frontend.content_head(features)).sum().backward()
    assert model.frontend.content_head[1].weight.grad is not None
    assert model.decoder.weight.grad is None
    optimizer.step()
    for key, value in previous.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
    runner().set_training_mode(model, frozen=False)
    assert model.backbone[1].training


def check_groups_preserve_old_lrs_and_separate_content_head():
    model = ToyC()
    groups = runner().query_optimizer_groups(model)
    assigned = {id(p): group for group in groups for p in group['params']}
    assert len(assigned) == sum(len(group['params']) for group in groups)
    assert set(assigned) == {id(p) for p in model.parameters() if p.requires_grad}
    for name, p in model.named_parameters():
        expected = 1e-5 if name.startswith('backbone.') else (
            1e-3 if name.startswith('frontend.') else 2.5e-5)
        assert assigned[id(p)]['lr'] == expected
    assert assigned[id(model.encoder.weight)]['weight_decay'] == 0
    assert assigned[id(model.frontend.content_head[0].weight)]['weight_decay'] == 0
    assert assigned[id(model.decoder.weight)]['weight_decay'] == 1.25e-4
    old_ids = {id(p) for name, p in model.named_parameters()
               if not name.startswith('frontend.content_head.')}
    content_ids = {id(p) for p in model.frontend.content_head.parameters()}
    for group in groups:
        ids = {id(p) for p in group['params']}
        assert not (ids & old_ids and ids & content_ids)
    runner().freeze_c_model(model)
    frozen_groups = runner().query_optimizer_groups(model)
    assert {id(p) for group in frozen_groups for p in group['params']} == content_ids


class QueryContentTrainingTests(unittest.TestCase):
    def test_content_loss_all_includes_dn_gradient(self):
        normal = torch.tensor(2., requires_grad=True)
        dn = torch.tensor(3., requires_grad=True)
        losses = {'loss_vfl': normal.square(), 'loss_bbox_dn_0': dn.square(),
                  'loss_fgl_dn': 2 * dn, 'loss_encoder': 3 * normal}
        original = dict(losses)
        objective = runner().content_training_loss(losses, 'all')
        self.assertEqual(float(objective), 25.)
        objective.backward()
        self.assertEqual(float(normal.grad), 7.)
        self.assertEqual(float(dn.grad), 8.)
        self.assertEqual(losses.keys(), original.keys())
        self.assertTrue(all(losses[key] is value for key, value in original.items()))

    def test_content_loss_normal_only_excludes_dn_gradient(self):
        normal = torch.tensor(2., requires_grad=True)
        dn = torch.tensor(3., requires_grad=True)
        losses = {'loss_vfl': normal.square(), 'loss_bbox_dn_0': dn.square(),
                  'loss_fgl_dn': 2 * dn, 'loss_encoder': 3 * normal}
        original = dict(losses)
        objective = runner().content_training_loss(losses, 'normal_only')
        self.assertEqual(float(objective), 10.)
        objective.backward()
        self.assertEqual(float(normal.grad), 7.)
        self.assertIsNone(dn.grad)
        self.assertEqual(losses.keys(), original.keys())
        self.assertTrue(all(losses[key] is value for key, value in original.items()))

    def test_content_loss_rejects_unknown_supervision(self):
        with self.assertRaises(ValueError):
            runner().content_training_loss({'loss_vfl': torch.tensor(1.)}, 'unknown')

    def test_normal_only_rejects_non_frozen_cli_before_setup(self):
        for mode in ('paired', 'capacity'):
            argv = ['train_query_content.py', '--config', 'unused.yml', '--checkpoint', 'unused.pth',
                    '--output-dir', 'unused', '--mode', mode, '--content-supervision', 'normal_only']
            with self.subTest(mode=mode), mock.patch('sys.argv', argv):
                with self.assertRaisesRegex(ValueError, 'normal_only.*frozen'):
                    runner().main()

    def test_batches_allow_only_eight_gpu_protocol_sizes(self):
        for batch in (8, 16, 32):
            runner().validate_total_batch_size(batch)
        for batch in (4, 12, 24, 64):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                runner().validate_total_batch_size(batch)

    def test_capacity_runs_two_real_adam_updates_and_releases_outputs(self):
        class CapacityModel(nn.Linear):
            previous = None

            def forward(self, samples, targets=None):
                if self.previous is not None:
                    assert self.previous() is None, 'previous output graph remains live'
                output = super().forward(samples)
                self.previous = weakref.ref(output)
                return output

        class Loss(nn.Module):
            def forward(self, output, targets, **kwargs):
                if kwargs['step'] == 1:
                    assert all(int(state['step']) == 1 for state in optimizer.state.values())
                return {'loss': output.square().mean()}

        class EMA:
            updates = 0

            def update(self, model):
                self.updates += 1

        model = CapacityModel(3, 2)
        initial = model.weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        ema = EMA()
        batches = [(torch.ones(2, 3), []) for _ in range(3)]
        result = runner().capacity_train_steps(model, model, Loss(), batches,
                                               optimizer, scaler, ema, torch.device('cpu'))
        self.assertEqual(result['capacity_steps'], 2)
        self.assertEqual(result['optimizer_updates'], 2)
        self.assertEqual(ema.updates, 2)
        self.assertTrue(all(int(state['step']) == 2 for state in optimizer.state.values()))
        self.assertFalse(torch.equal(initial, model.weight))
        self.assertIsNone(model.previous())

    def test_capacity_rejects_nonfinite_loss(self):
        class CapacityModel(nn.Linear):
            def forward(self, samples, targets=None):
                return super().forward(samples)

        class Loss(nn.Module):
            def forward(self, output, targets, **kwargs):
                return {'loss': output.sum() * float('nan')}

        model = CapacityModel(3, 2)
        optimizer = torch.optim.AdamW(model.parameters())
        with self.assertRaises(FloatingPointError):
            runner().capacity_train_steps(model, model, Loss(), [(torch.ones(2, 3), [])],
                                          optimizer, torch.cuda.amp.GradScaler(enabled=False),
                                          runner()._NoEMA(), torch.device('cpu'))
        self.assertFalse(optimizer.state)

    def test_complete_c_load_allows_only_missing_content_head(self):
        with tempfile.TemporaryDirectory() as directory:
            check_complete_c_load_allows_only_missing_content_head(Path(directory))

    def test_missing_old_c_tensor_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for key in ('frontend.score.weight', 'refiner.weight'):
                with self.subTest(key=key):
                    check_missing_old_c_tensor_is_rejected(Path(directory), key)

    def test_non_c_and_existing_content_checkpoints_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            check_non_c_and_existing_content_checkpoints_are_rejected(Path(directory))

    def test_freeze_keeps_decoder_train_and_bn_buffers_unchanged(self):
        check_freeze_keeps_decoder_train_and_bn_buffers_unchanged()

    def test_groups_preserve_old_lrs_and_separate_content_head(self):
        check_groups_preserve_old_lrs_and_separate_content_head()


if __name__ == '__main__':
    unittest.main()
