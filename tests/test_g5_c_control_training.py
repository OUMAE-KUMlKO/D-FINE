"""The score-only C control uses the original one-epoch trainable G5 pair path."""
from contextlib import ExitStack, contextmanager
import importlib
import inspect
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


class ControlDetector(nn.Module):
    def __init__(self, content=False):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 3))
        self.backbone[0].requires_grad_(False)
        self.encoder = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3))
        self.decoder = nn.Linear(3, 3)
        self.refiner = nn.Linear(3, 3)
        self.frontend = nn.Module()
        self.frontend.projection = nn.Linear(3, 3)
        if content:
            self.frontend.content_head = nn.Linear(3, 3)
        for parameter in self.parameters():
            nn.init.constant_(parameter, .12345)

    def forward(self, samples, targets=None):
        features = self.frontend.projection(self.encoder(self.backbone(samples)))
        if hasattr(self.frontend, 'content_head'):
            features = features + self.frontend.content_head(features)
        return self.refiner(self.decoder(features))


class ControlLoss(nn.Module):
    weight_dict = {'loss': 1}

    def get_loss(self, output):
        return {'loss': output.square().mean()}

    def forward(self, output, targets, **kwargs):
        return self.get_loss(output)


class Samples:
    def to(self, device):
        return torch.ones(2, 3)


class Loader:
    def __init__(self, size):
        self.dataset = range(size)
        self.sampler = SimpleNamespace()
        self.collate_fn = SimpleNamespace(scales=[512, 800])
        self.yielded = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return 404

    def __iter__(self):
        for step in range(404):
            self.yielded += 1
            yield Samples(), [{'image_id': step * 2}, {'image_id': step * 2 + 1}]


class CControlTrainingTests(unittest.TestCase):
    def require_control_api(self):
        self.assertIn('score_only_control', inspect.signature(
            runner().validate_g5_pair_options).parameters,
            'The score-only C control must be an explicit, backward-compatible option')

    @contextmanager
    def main_case(self, content=False, control=True, mode='g5_pair'):
        from src.misc import dist_utils
        import src.core
        import src.solver.det_engine

        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            model, train, val = ControlDetector(content), Loader(6471), Loader(548)
            cfg = SimpleNamespace(
                yaml_cfg={'epochs': 1, 'train_dataloader': {'total_batch_size': 16},
                          'DFINECriterion': {'weight_dict': {'loss_ddf': 0}}, 'clip_max_norm': .1},
                model=model, criterion=ControlLoss(), postprocessor=mock.Mock(),
                train_dataloader=train, val_dataloader=val, evaluator=object())
            output = Path(temporary) / 'c_frontend'
            argv = ['train_query_content.py', '--config', 'unused.yml', '--checkpoint',
                    'unused.pth', '--output-dir', str(output), '--seed', '2', '--mode',
                    mode, '--g5-update', 'trainable', '--amp-init-scale', '512']
            if control:
                argv.append('--score-only-control')
            metrics = {'coco_eval_bbox': [.4] * 12}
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
            yield SimpleNamespace(model=model, train=train, output=output, evaluate=evaluate)

    def test_control_options_reject_wrong_modes_policy_and_preserve_fixed_protocol(self):
        self.require_control_api()
        for mode in ('g5_pair', 'g5_pair_capacity'):
            runner().validate_g5_pair_options(mode, 'trainable', 2, score_only_control=True)
            runner().validate_g5_pair_options(mode, 'frozen', 2)
            runner().validate_g5_pair_options(mode, 'trainable', 2)
            for policy, seed in (('frozen', 2), (None, 2), ('trainable', 0)):
                with self.subTest(mode=mode, policy=policy, seed=seed), self.assertRaises(ValueError):
                    runner().validate_g5_pair_options(mode, policy, seed, score_only_control=True)
            for supervision, epochs, batch in (('normal_only', 1, 16), ('all', 4, 16), ('all', 1, 8)):
                with self.assertRaises(ValueError):
                    runner().validate_training_protocol(mode, supervision, epochs, batch)
            with self.assertRaises(ValueError):
                runner().validate_amp_probe_options(mode, None, 1024, 2)
        for mode in ('frozen', 'paired', 'capacity', 'frontend_joint',
                     'joint_tune', 'joint_capacity', 'joint_probe'):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                runner().validate_g5_pair_options(mode, None, 2, score_only_control=True)

    def test_cli_rejects_control_misuse_before_distributed_setup(self):
        self.require_control_api()
        from src.misc import dist_utils
        for mode, policy in (('g5_pair', 'frozen'), ('joint_tune', None)):
            argv = ['train_query_content.py', '--config', 'unused.yml', '--checkpoint',
                    'unused.pth', '--output-dir', 'unused', '--mode', mode,
                    '--seed', '2', '--score-only-control']
            if policy:
                argv.extend(['--g5-update', policy])
            with self.subTest(mode=mode), mock.patch('sys.argv', argv), \
                    mock.patch.object(dist_utils, 'setup_distributed') as setup:
                with self.assertRaises(ValueError):
                    runner().main()
                setup.assert_not_called()

    def test_main_rejects_head_mismatch_for_default_pair_and_control(self):
        self.require_control_api()
        for mode in ('g5_pair', 'g5_pair_capacity'):
            for content, control in ((False, False), (True, True)):
                with self.subTest(mode=mode, control=control), \
                        self.main_case(content, control, mode) as case:
                    with self.assertRaisesRegex(ValueError, 'content'):
                        runner().main()
                    self.assertEqual(case.train.yielded, 0)
                    case.evaluate.assert_not_called()

    def test_no_head_capacity_has_real_family_gradients_weight_and_ema_updates(self):
        self.require_control_api()
        runner().validate_g5_pair_options('g5_pair_capacity', 'trainable', 2,
                                         score_only_control=True)
        model = ControlDetector()
        flags = {key: parameter.requires_grad for key, parameter in model.named_parameters()}
        optimizer = torch.optim.AdamW(runner().pair_optimizer_groups(model, 'trainable'),
                                     betas=(.9, .999))
        ema = runner().PairEMA(model, optimizer)
        reference = runner().snapshot_pair_state(model, ema)
        result = runner().capacity_train_steps(
            model, model, ControlLoss(), [(torch.ones(2, 3), [])] * 2, optimizer,
            torch.cuda.amp.GradScaler(enabled=False), ema, torch.device('cpu'),
            diagnostics=True, g5_update='trainable')
        self.assertEqual(result['optimizer_updates'], 2)
        self.assertEqual(result['ema_updates'], 2)
        self.assertEqual(result['skipped_updates'], 0)
        self.assertTrue(model.training)
        self.assertFalse(model.encoder[1].training)
        self.assertEqual(flags, {key: parameter.requires_grad for key, parameter in model.named_parameters()})
        self.assertFalse(any(key.startswith(runner().CONTENT_PREFIX) for key in model.state_dict()))
        self.assertNotIn('content_head', {group['name'] for group in optimizer.param_groups})
        for evidence in result['module_diagnostics']:
            self.assertEqual(set(evidence), {'backbone', 'encoder', 'decoder', 'refiner', 'frontend'})
            for values in evidence.values():
                for key in ('gradient_max_abs', 'parameter_max_abs_change', 'ema_max_abs_change'):
                    self.assertGreater(values[key], 0)
        state = runner().check_pair_state(model, ema, reference, 'trainable')
        self.assertTrue(state['fixed_state_unchanged'])
        self.assertFalse(state['g5_state_unchanged'])

    def test_main_no_head_full_epoch_records_404_updates_trace_and_control_metadata(self):
        self.require_control_api()
        with self.main_case() as case:
            runner().main()
            self.assertEqual(case.train.yielded, 404)
            self.assertEqual(case.evaluate.call_count, 2)
            status = json.loads((case.output / 'status.json').read_text())
            provenance = json.loads((case.output / 'provenance.json').read_text())
            checkpoint = torch.load(case.output / 'last.pth', map_location='cpu')
            self.assertEqual(status['status'], 'completed')
            self.assertEqual(status['completed_epochs'], 1)
            for key in ('attempted_updates', 'optimizer_updates', 'ema_updates'):
                self.assertEqual(status[key], 404)
            self.assertEqual(status['skipped_updates'], 0)
            for payload in (status, provenance, checkpoint):
                self.assertTrue(payload['score_only_control'])
                self.assertIsNone(payload['content_head_lr'])
                self.assertEqual(payload['g5_update'], 'trainable')
                self.assertEqual(payload['amp_init_scale'], 512)
                self.assertEqual(payload['bn_policy'], 'eval_both')
            self.assertTrue(status['fixed_state_unchanged'])
            self.assertFalse(status['g5_state_unchanged'])
            self.assertEqual(checkpoint['ema_updates'], 404)
            for state in (checkpoint['model'], checkpoint['ema']['module']):
                self.assertFalse(any(key.startswith(runner().CONTENT_PREFIX) for key in state))
            rows = [json.loads(line) for line in
                    (case.output / 'pair_trace_rank0.jsonl').read_text().splitlines()]
            self.assertEqual([row['step'] for row in rows], list(range(404)))
            self.assertEqual([row['image_ids'] for row in rows],
                             [[step * 2, step * 2 + 1] for step in range(404)])
            self.assertTrue(all(row['optimizer_updated'] for row in rows))
            self.assertTrue(all(row['input_hw'] == [2, 3] for row in rows))


if __name__ == '__main__':
    unittest.main()
