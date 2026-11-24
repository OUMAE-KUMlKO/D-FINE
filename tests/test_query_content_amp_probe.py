"""Focused CPU checks for the bounded, transient joint AMP diagnostic."""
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


class AMPProbeTests(unittest.TestCase):
    def test_probe_options_bound_attempts_and_preserve_other_modes(self):
        self.assertTrue(hasattr(runner(), 'validate_amp_probe_options'))
        validate = runner().validate_amp_probe_options
        self.assertEqual(validate('joint_probe', None, 1024, 2), 120)
        self.assertEqual(validate('joint_probe', 8, 512, 2), 8)
        for steps in (0, -1, 121):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                validate('joint_probe', steps, 1024, 2)
        with self.assertRaises(ValueError):
            validate('joint_probe', 120, 1024, 0)
        for mode in ('frozen', 'paired', 'capacity', 'frontend_joint',
                     'joint_tune', 'joint_capacity'):
            self.assertIsNone(validate(mode, None, 1024, 0))
            for steps, scale in ((None, 512), (120, 1024), (1, 1024)):
                with self.subTest(mode=mode, steps=steps), self.assertRaises(ValueError):
                    validate(mode, steps, scale, 0)
        runner().validate_training_protocol('joint_probe', 'all', 4, 16)
        for epochs, batch, supervision in ((5, 16, 'all'), (4, 8, 'all'),
                                           (4, 16, 'normal_only')):
            with self.assertRaises(ValueError):
                runner().validate_training_protocol('joint_probe', supervision, epochs, batch)

    def test_cli_rejects_probe_options_before_distributed_setup(self):
        self.assertTrue(hasattr(runner(), 'validate_amp_probe_options'))
        for mode, options in (('joint_tune', ['--amp-init-scale', '512']),
                              ('paired', ['--probe-steps', '120']),
                              ('joint_probe', ['--probe-steps', '121']),
                              ('joint_probe', ['--content-supervision', 'normal_only'])):
            argv = ['train_query_content.py', '--config', 'unused.yml', '--checkpoint',
                    'unused.pth', '--output-dir', 'unused', '--seed', '2', '--mode', mode]
            with self.subTest(mode=mode, options=options), mock.patch('sys.argv', argv + options):
                with self.assertRaises(ValueError):
                    runner().main()

    def test_gradient_diagnostics_identify_original_bad_tensors_without_mutation(self):
        self.assertTrue(hasattr(runner(), 'inspect_nonfinite_gradients'))
        model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        model[0].weight.grad[0, 0] = float('inf')
        model[1].bias.grad[0] = float('nan')
        gradients = {key: parameter.grad.clone() for key, parameter in model.named_parameters()}
        rng = torch.random.get_rng_state().clone()
        diagnostic = runner().inspect_nonfinite_gradients(model)
        self.assertEqual(diagnostic['stage'], 'after_unscale_after_ddp_before_clip')
        self.assertFalse(diagnostic['can_identify_first_source_or_rank'])
        self.assertEqual(diagnostic['gradient_tensors'], 4)
        entries = {item['name']: item for item in diagnostic['nonfinite_gradients']}
        self.assertEqual(set(entries), {'0.weight', '1.bias'})
        self.assertEqual(entries['0.weight']['module'], '0')
        self.assertEqual(entries['0.weight']['positive_inf_count'], 1)
        self.assertEqual(entries['1.bias']['nan_count'], 1)
        json.dumps(diagnostic, allow_nan=False)
        for key, parameter in model.named_parameters():
            torch.testing.assert_close(parameter.grad, gradients[key], equal_nan=True)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_finite_safe_probe_scalar_representation(self):
        self.assertTrue(hasattr(runner(), 'probe_scalar'))
        values = [runner().probe_scalar(torch.tensor(value))
                  for value in (1.25, float('nan'), float('inf'), float('-inf'))]
        self.assertEqual(values, [1.25, 'nan', 'inf', '-inf'])
        self.assertEqual(json.loads(json.dumps(values, allow_nan=False)), values)

    def test_main_stops_at_120_attempts_including_skips_without_revalidation_or_save(self):
        self.assertTrue(hasattr(runner(), 'inspect_nonfinite_gradients'))
        from src.misc import dist_utils
        import src.core
        import src.solver.det_engine

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Linear(3, 1)
                self.calls = 0
                self.backbone.weight.register_hook(
                    lambda gradient: gradient * float('inf') if self.calls in (2, 60)
                    else gradient)

            def to(self, *args, **kwargs):
                return self

            def forward(self, samples, targets=None):
                self.calls += 1
                return self.backbone(samples)

        class Criterion(nn.Module):
            weight_dict = {'loss': 1}

            def to(self, *args, **kwargs):
                return self

            def get_loss(self, output):
                return {'loss': output.square().mean()}

            def forward(self, output, targets, **kwargs):
                return self.get_loss(output)

        class Samples:
            def to(self, device):
                return torch.ones(2, 1, 2, 3)

        class Loader:
            def __init__(self, size):
                self.dataset = range(size)
                self.sampler = SimpleNamespace()
                self.yielded = 0
                self.epochs = []

            def set_epoch(self, epoch):
                self.epochs.append(epoch)

            def __iter__(self):
                for step in range(130):
                    self.yielded += 1
                    yield Samples(), [{'image_id': step * 2}, {'image_id': step * 2 + 1}]

        model, train, val = Model(), Loader(6471), Loader(548)
        cfg = SimpleNamespace(
            yaml_cfg={'epochs': 4, 'train_dataloader': {'total_batch_size': 16},
                      'DFINECriterion': {'weight_dict': {'loss_ddf': 0}}, 'clip_max_norm': .1},
            model=model, criterion=Criterion(), postprocessor=mock.Mock(),
            train_dataloader=train, val_dataloader=val, evaluator=object())
        metrics = {'coco_eval_bbox': [.4] * 12}
        scalers = []

        class CPUScaler:
            """AMP test double: preserve unscale/skip order while using real CPU Adam updates."""
            def __init__(self, init_scale):
                self.current_scale = init_scale

            def get_scale(self):
                return self.current_scale

            def scale(self, loss):
                return loss * self.current_scale

            def unscale_(self, optimizer):
                self.found_inf = False
                for group in optimizer.param_groups:
                    for parameter in group['params']:
                        if parameter.grad is not None:
                            parameter.grad.div_(self.current_scale)
                            self.found_inf |= not bool(torch.isfinite(parameter.grad).all())

            def step(self, optimizer):
                if not self.found_inf:
                    optimizer.step()

            def update(self):
                if self.found_inf:
                    self.current_scale /= 2

        def make_scaler(**kwargs):
            scaler = CPUScaler(**kwargs)
            scalers.append(scaler)
            return scaler

        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            output = Path(temporary) / 'probe'
            argv = ['train_query_content.py', '--config', 'unused.yml', '--checkpoint',
                    'unused.pth', '--output-dir', str(output), '--seed', '2',
                    '--mode', 'joint_probe']
            stack.enter_context(mock.patch('sys.argv', argv))
            stack.enter_context(mock.patch('builtins.print'))
            stack.enter_context(mock.patch.object(src.core, 'YAMLConfig', return_value=cfg))
            stack.enter_context(mock.patch.object(runner(), 'load_joint_checkpoint',
                                                 return_value={'expected_metrics': metrics}))
            for name, kwargs in {
                'setup_distributed': {}, 'get_world_size': {'return_value': 8},
                'get_rank': {'return_value': 0}, 'is_main_process': {'return_value': True},
                'warp_loader': {'side_effect': lambda loader, **kw: loader},
                'warp_model': {'side_effect': lambda module, **kw: module},
                'all_gather': {'side_effect': lambda value: [value] * 8}, 'cleanup': {},
            }.items():
                stack.enter_context(mock.patch.object(dist_utils, name, **kwargs))
            stack.enter_context(mock.patch('torch.distributed.barrier'))
            stack.enter_context(mock.patch('torch.cuda.amp.GradScaler', side_effect=make_scaler))
            evaluate = stack.enter_context(mock.patch.object(src.solver.det_engine, 'evaluate',
                                                            return_value=(metrics, None)))
            save = stack.enter_context(mock.patch('torch.save'))
            runner().main()
            self.assertEqual(model.calls, 120)
            self.assertEqual(train.yielded, 120)
            self.assertEqual(train.epochs, [0])
            self.assertEqual(evaluate.call_count, 1)
            self.assertEqual(evaluate.call_args.kwargs['epoch'], -1)
            save.assert_not_called()
            status = json.loads((output / 'status.json').read_text())
            self.assertEqual(status['status'], 'completed')
            self.assertEqual(status['attempted_updates'], 120)
            self.assertEqual(status['optimizer_updates'], 118)
            self.assertEqual(status['skipped_updates'], 2)
            self.assertEqual(status['ema_updates'], 118)
            self.assertEqual(status['amp_final_scale'], 256)
            self.assertEqual(status['completed_epochs'], 0)
            self.assertEqual(len(status['rank_summaries']), 8)
            records = [json.loads(line) for line in
                       (output / 'amp_probe_rank0.jsonl').read_text().splitlines()]
            self.assertEqual(len(records), 120)
            self.assertEqual(records[-1]['image_ids'], [238, 239])
            self.assertEqual(records[-1]['input_hw'], [2, 3])
            for index in (1, 59):
                event = records[index]
                self.assertFalse(event['optimizer_updated'])
                self.assertEqual(event['amp_scale_after'], event['amp_scale_before'] / 2)
                self.assertEqual([item['name'] for item in event['nonfinite_gradients']],
                                 ['backbone.weight'])
                self.assertEqual(event['grad_norm'], 'inf')
            provenance = json.loads((output / 'provenance.json').read_text())
            self.assertTrue(provenance['diagnostic_only'])
            self.assertEqual(provenance['comparison_variable'], 'amp_init_scale')
            self.assertEqual(provenance['amp_init_scale'], 1024)
            self.assertEqual(scalers[0].get_scale(), 256)


if __name__ == '__main__':
    unittest.main()
