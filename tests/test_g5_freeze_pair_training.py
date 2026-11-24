"""Parameter-update intervention keeps gradients, clipping and fixed state controlled."""
from copy import deepcopy
from contextlib import ExitStack
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from torch import nn


def runner():
    return importlib.import_module('tools.train_query_content')


class PairDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 3))
        self.backbone[0].requires_grad_(False)
        self.encoder = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3))
        self.decoder = nn.Linear(3, 3)
        self.refiner = nn.Linear(3, 3)
        self.frontend = nn.Module()
        self.frontend.projection = nn.Linear(3, 3)
        self.frontend.content_head = nn.Linear(3, 3)
        for parameter in self.parameters():
            nn.init.constant_(parameter, .12345)

    def forward(self, samples, targets=None):
        features = self.encoder(self.backbone(samples))
        features = self.frontend.projection(features)
        features = features + self.frontend.content_head(features)
        return self.refiner(self.decoder(features))


class PairLoss(nn.Module):
    weight_dict = {'loss': 1}

    def get_loss(self, output):
        return {'loss': output.square().mean()}

    def forward(self, output, targets, **kwargs):
        return self.get_loss(output)


class FreezePairTests(unittest.TestCase):
    def require_pair_api(self):
        for name in ('pair_optimizer_groups', 'PairEMA', 'snapshot_pair_state',
                     'check_pair_state', 'validate_g5_pair_options'):
            self.assertTrue(hasattr(runner(), name), name)

    def make_case(self, model, policy):
        optimizer = torch.optim.AdamW(runner().pair_optimizer_groups(model, policy),
                                      betas=(.9, .999))
        ema = runner().PairEMA(model, optimizer)
        reference = runner().snapshot_pair_state(model, ema)
        return optimizer, ema, reference

    def test_protocol_rejects_mixed_modes_wrong_seed_scale_and_budget(self):
        self.require_pair_api()
        for mode in ('g5_pair', 'g5_pair_capacity'):
            for policy in ('frozen', 'trainable'):
                runner().validate_g5_pair_options(mode, policy, 2)
                runner().validate_training_protocol(mode, 'all', 1, 16)
                self.assertIsNone(runner().validate_amp_probe_options(mode, None, 512, 2))
            for seed, policy in ((0, 'frozen'), (2, None)):
                with self.assertRaises(ValueError):
                    runner().validate_g5_pair_options(mode, policy, seed)
            for epochs, batch in ((4, 16), (1, 8)):
                with self.assertRaises(ValueError):
                    runner().validate_training_protocol(mode, 'all', epochs, batch)
            for steps, scale in ((120, 512), (None, 1024)):
                with self.assertRaises(ValueError):
                    runner().validate_amp_probe_options(mode, steps, scale, 2)
        with self.assertRaises(ValueError):
            runner().validate_g5_pair_options('joint_tune', 'frozen', 2)

    def test_identical_first_gradients_clip_and_frontend_update_only_g5_update_differs(self):
        self.require_pair_api()
        source = PairDetector()
        flags = {k: p.requires_grad for k, p in source.named_parameters()}
        cases, gradients, norms, outputs = {}, {}, {}, {}
        for policy in ('frozen', 'trainable'):
            model = deepcopy(source)
            optimizer, ema, reference = self.make_case(model, policy)
            runner().set_training_mode(model, True)
            self.assertTrue(model.training)
            self.assertFalse(model.encoder[1].training)
            self.assertEqual({k: p.requires_grad for k, p in model.named_parameters()}, flags)
            output = model(torch.ones(2, 3))
            outputs[policy] = output.detach().clone()
            output.square().mean().backward()
            gradients[policy] = {k: p.grad.clone() for k, p in model.named_parameters()
                                 if p.grad is not None}
            norms[policy] = torch.nn.utils.clip_grad_norm_(model.parameters(), .1)
            optimizer.step()
            ema.update(model)
            result = runner().check_pair_state(model, ema, reference, policy)
            self.assertTrue(result['fixed_state_unchanged'])
            self.assertEqual(result['g5_state_unchanged'], policy == 'frozen')
            cases[policy] = (model, ema)
        self.assertTrue(torch.equal(outputs['frozen'], outputs['trainable']))
        self.assertTrue(torch.equal(norms['frozen'], norms['trainable']))
        self.assertEqual(set(gradients['frozen']), set(gradients['trainable']))
        for key, value in gradients['frozen'].items():
            self.assertTrue(torch.equal(value, gradients['trainable'][key]), key)
        for key in source.state_dict():
            if key.startswith('frontend.'):
                self.assertTrue(torch.equal(cases['frozen'][0].state_dict()[key],
                                            cases['trainable'][0].state_dict()[key]), key)
                self.assertTrue(torch.equal(cases['frozen'][1].module.state_dict()[key],
                                            cases['trainable'][1].module.state_dict()[key]), key)
                self.assertFalse(torch.equal(source.state_dict()[key],
                                             cases['frozen'][0].state_dict()[key]), key)

    def test_capacity_has_real_gradients_and_policy_correct_parameter_and_ema_updates(self):
        self.require_pair_api()
        for policy in ('frozen', 'trainable'):
            with self.subTest(policy=policy):
                model = PairDetector()
                optimizer, ema, reference = self.make_case(model, policy)
                result = runner().capacity_train_steps(
                    model, model, PairLoss(), [(torch.ones(2, 3), [])] * 3,
                    optimizer, torch.cuda.amp.GradScaler(enabled=False), ema,
                    torch.device('cpu'), diagnostics=True, g5_update=policy)
                self.assertEqual(result['optimizer_updates'], 2)
                for evidence in result['module_diagnostics']:
                    for family, values in evidence.items():
                        self.assertGreater(values['gradient_max_abs'], 0)
                        expected_zero = policy == 'frozen' and family not in ('frontend', 'content_head')
                        for key in ('parameter_max_abs_change', 'ema_max_abs_change'):
                            if expected_zero:
                                self.assertEqual(values[key], 0)
                            else:
                                self.assertGreater(values[key], 0)
                self.assertTrue(runner().check_pair_state(model, ema, reference, policy)
                                ['fixed_state_unchanged'])

    def test_fixed_state_check_rejects_buffer_drift_and_frozen_parameter_change(self):
        self.require_pair_api()
        for key in ('encoder.1.running_mean', 'decoder.bias'):
            model = PairDetector()
            optimizer, ema, reference = self.make_case(model, 'frozen')
            with torch.no_grad():
                model.state_dict()[key].add_(.1)
            with self.assertRaises(RuntimeError):
                runner().check_pair_state(model, ema, reference, 'frozen')

    def test_main_runs_one_full_epoch_records_404_updates_and_saves_policy_state(self):
        self.require_pair_api()
        from src.misc import dist_utils
        import src.core
        import src.solver.det_engine

        class Samples:
            def to(self, device):
                return torch.ones(2, 3)

        class Loader:
            def __init__(self, size):
                self.dataset = range(size)
                self.sampler = SimpleNamespace()
                self.yielded = 0

            def set_epoch(self, epoch):
                self.epoch = epoch

            def __len__(self):
                return 404

            def __iter__(self):
                for step in range(404):
                    self.yielded += 1
                    yield Samples(), [{'image_id': step * 2}, {'image_id': step * 2 + 1}]

        metrics = {'coco_eval_bbox': [.4] * 12}
        for policy in ('frozen', 'trainable'):
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
                model, train, val = PairDetector(), Loader(6471), Loader(548)
                cfg = SimpleNamespace(
                    yaml_cfg={'epochs': 1, 'train_dataloader': {'total_batch_size': 16},
                              'DFINECriterion': {'weight_dict': {'loss_ddf': 0}}, 'clip_max_norm': .1},
                    model=model, criterion=PairLoss(), postprocessor=mock.Mock(),
                    train_dataloader=train, val_dataloader=val, evaluator=object())
                output = Path(temporary) / policy
                argv = ['train_query_content.py', '--config', 'unused.yml', '--checkpoint',
                        'unused.pth', '--output-dir', str(output), '--seed', '2', '--mode',
                        'g5_pair', '--g5-update', policy, '--amp-init-scale', '512']
                stack.enter_context(mock.patch('sys.argv', argv))
                stack.enter_context(mock.patch('builtins.print'))
                stack.enter_context(mock.patch.object(model, 'to', return_value=model))
                stack.enter_context(mock.patch.object(src.core, 'YAMLConfig', return_value=cfg))
                stack.enter_context(mock.patch.object(runner(), 'load_joint_checkpoint',
                                                     return_value={'expected_metrics': metrics}))
                for name, kwargs in {
                    'setup_distributed': {}, 'get_world_size': {'return_value': 8},
                    'get_rank': {'return_value': 0}, 'is_main_process': {'return_value': True},
                    'warp_loader': {'side_effect': lambda loader, **kw: loader},
                    'warp_model': {'side_effect': lambda module, **kw: module},
                    'all_gather': {'side_effect': lambda value: [value] * 8},
                    'reduce_dict': {'side_effect': lambda value: value}, 'cleanup': {},
                }.items():
                    stack.enter_context(mock.patch.object(dist_utils, name, **kwargs))
                stack.enter_context(mock.patch('torch.distributed.barrier'))
                evaluate = stack.enter_context(mock.patch.object(src.solver.det_engine, 'evaluate',
                                                                return_value=(metrics, None)))
                runner().main()
                self.assertEqual(train.yielded, 404)
                self.assertEqual(evaluate.call_count, 2)
                status = json.loads((output / 'status.json').read_text())
                self.assertEqual(status['completed_epochs'], 1)
                self.assertEqual(status['attempted_updates'], 404)
                self.assertEqual(status['optimizer_updates'], 404)
                self.assertEqual(status['ema_updates'], 404)
                self.assertEqual(status['skipped_updates'], 0)
                self.assertEqual(status['g5_update'], policy)
                self.assertEqual(status['amp_init_scale'], 512)
                self.assertEqual(status['bn_policy'], 'eval_both')
                self.assertTrue(status['fixed_state_unchanged'])
                self.assertEqual(status['g5_state_unchanged'], policy == 'frozen')
                rows = [json.loads(line) for line in
                        (output / 'pair_trace_rank0.jsonl').read_text().splitlines()]
                self.assertEqual([row['step'] for row in rows], list(range(404)))
                checkpoint = torch.load(output / 'last.pth', map_location='cpu')
                self.assertEqual(checkpoint['g5_update'], policy)
                self.assertEqual(checkpoint['ema_updates'], 404)


if __name__ == '__main__':
    unittest.main()
