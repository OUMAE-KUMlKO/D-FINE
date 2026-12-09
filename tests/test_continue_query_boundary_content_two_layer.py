import copy
import importlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch


def source_states():
    model = {f'base.{i}': torch.zeros(1) for i in range(1272)}
    for prefix in ('boundary_content.head.', 'boundary_content_second.head.'):
        model.update({f'{prefix}{i}': torch.zeros(1) for i in range(12)})
    state = dict(last_epoch=85, model=model,
        ema=dict(module={key: value+1 for key, value in model.items()}, updates=34744),
        optimizer=dict(state={0: dict(step=torch.tensor(34731.)), 1: dict(step=torch.tensor(34731.))},
                       param_groups=[dict(lr=1.25e-5), dict(lr=2.5e-4)]),
        scaler=dict(scale=256.), lr_scheduler=dict(last_epoch=86),
        lr_warmup_scheduler=dict(last_step=34744, warmup_duration=500))
    evaluated = dict(completed_epochs=101, epoch=100, native_last_epoch=85,
        model=copy.deepcopy(state['model']), ema=copy.deepcopy(state['ema']),
        metrics=dict(coco_eval_bbox=[.3032569699670797]*12))
    return state, evaluated


class TwoLayerContinuationTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.continue_query_boundary_content_two_layer'),
                             'two-layer continuation without rollback is missing')
        self.module = importlib.import_module('tools.continue_query_boundary_content_two_layer')

    def test_source_internal86_is_distinct_from_outer101(self):
        state, evaluated = source_states()
        info = self.module.resume_metadata(state, evaluated, 120)
        self.assertEqual((info['start_epoch'], info['end_epoch']), (86, 120))
        self.assertEqual(info['source_internal_completed_epochs'], 86)
        self.assertEqual(info['source_outer_completed_epochs'], 101)
        self.assertEqual(info['optimizer_updates'], 34731)
        self.assertEqual(info['ema_updates'], 34744)
        self.assertEqual(info['skipped_updates'], 13)

    def test_incomplete_or_confused_resume_state_is_rejected(self):
        for error in ('outer_as_internal', 'missing_optimizer', 'missing_second_head',
                      'counter', 'ema_counter', 'warmup', 'outer_metadata'):
            with self.subTest(error=error):
                state, evaluated = source_states()
                if error == 'outer_as_internal': state['last_epoch'] = 100
                if error == 'missing_optimizer': del state['optimizer']
                if error == 'missing_second_head': del state['model']['boundary_content_second.head.0']
                if error == 'counter': state['optimizer']['state'][1]['step'] += 1
                if error == 'ema_counter': state['ema']['updates'] = 101*404
                if error == 'warmup': state['lr_warmup_scheduler']['last_step'] = 100
                if error == 'outer_metadata': evaluated['completed_epochs'] = 120
                with self.assertRaises(ValueError):
                    self.module.resume_metadata(state, evaluated, 120)

    def test_evaluated_raw_and_ema_must_match_their_own_complete_state(self):
        state, evaluated = source_states()
        self.module.verify_source_tensors(state, evaluated)
        evaluated['model'], evaluated['ema']['module'] = evaluated['ema']['module'], evaluated['model']
        with self.assertRaises(ValueError):
            self.module.verify_source_tensors(state, evaluated)

    def test_lr_factor_preserves_moments_and_survives_scheduler_and_warmup_restore(self):
        self.assertTrue(hasattr(self.module, 'apply_learning_rate_factor'),
                        'restored learning-rate scaling is missing')
        from src.optim.warmup import LinearWarmup

        def make_optimizer():
            parameters = [torch.nn.Parameter(torch.ones(1)) for _ in range(2)]
            optimizer = torch.optim.AdamW([
                dict(params=[parameters[0]], lr=1.25e-5),
                dict(params=[parameters[1]], lr=2.5e-4)], weight_decay=1.25e-4)
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [500], gamma=.1)
            warmup = LinearWarmup(scheduler, 500, last_step=499)
            return parameters, optimizer, scheduler, warmup

        parameters, optimizer, scheduler, warmup = make_optimizer()
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            sum(parameter.square().sum() for parameter in parameters).backward()
            optimizer.step()
            scheduler.step()
        before = copy.deepcopy(dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                    warmup=warmup.state_dict()))
        rates = self.module.apply_learning_rate_factor(optimizer, scheduler, warmup, .1)
        self.assertEqual(rates, [1.25e-6, 2.5e-5])
        after = dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), warmup=warmup.state_dict())
        for key, state in before['optimizer']['state'].items():
            for name, value in state.items():
                torch.testing.assert_close(after['optimizer']['state'][key][name], value, atol=0, rtol=0)
        for original, actual in zip(before['optimizer']['param_groups'], after['optimizer']['param_groups']):
            for key, value in original.items():
                self.assertEqual(actual[key], value*.1 if key in ('lr', 'initial_lr') else value)
        for key, value in before['scheduler'].items():
            self.assertEqual(after['scheduler'][key],
                             [rate*.1 for rate in value] if key in ('base_lrs', '_last_lr') else value)
        for key, value in before['warmup'].items():
            self.assertEqual(after['warmup'][key],
                             [rate*.1 for rate in value] if key == 'warmup_end_values' else value)
        payload = io.BytesIO()
        torch.save(after, payload)
        payload.seek(0)
        saved = torch.load(payload, weights_only=False)
        parameters2, optimizer2, scheduler2, warmup2 = make_optimizer()
        optimizer2.load_state_dict(saved['optimizer'])
        scheduler2.load_state_dict(saved['scheduler'])
        warmup2.load_state_dict(saved['warmup'])
        self.assertTrue(warmup2.finished())
        self.assertEqual(warmup2.last_step, warmup.last_step)
        for _ in range(2):
            optimizer2.zero_grad(set_to_none=True)
            sum(parameter.square().sum() for parameter in parameters2).backward()
            optimizer2.step()
            scheduler2.step()
            warmup2.step()
            self.assertEqual([group['lr'] for group in optimizer2.param_groups], rates)
        self.assertEqual({int(state['step']) for state in optimizer2.state.values()}, {5})

    def make_loop_solver(self, output):
        solver = object.__new__(self.module.TwoLayerContentContinuation)
        solver.model = torch.nn.Linear(1, 1)
        solver.optimizer = torch.optim.AdamW([
            dict(params=[solver.model.weight], lr=1.25e-5),
            dict(params=[solver.model.bias], lr=2.5e-4)], weight_decay=1.25e-4)
        for parameter in solver.model.parameters(): parameter.grad = torch.ones_like(parameter)
        solver.optimizer.step()
        for state in solver.optimizer.state.values(): state['step'].fill_(34731)
        solver.lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(solver.optimizer, [500], gamma=.1)
        solver.lr_scheduler.last_epoch = 86
        solver.lr_warmup_scheduler = SimpleNamespace(finished=lambda: True)
        solver.ema = SimpleNamespace(updates=34744)
        solver.last_epoch = 85
        solver.resume_info = self.module.resume_metadata(*source_states(), 120)
        solver.output_dir = Path(output)
        solver.cfg = SimpleNamespace(epochs=120, clip_max_norm=.1, print_freq=10, resume='source/best_stg2.pth')
        solver.train_dataloader = SimpleNamespace(set_epoch=mock.Mock(),
            sampler=SimpleNamespace(set_epoch=mock.Mock()))
        solver.criterion, solver.device, solver.scaler, solver.writer = None, 'cpu', None, None
        solver.load_resume_state = mock.Mock(side_effect=AssertionError('unexpected automatic reload'))
        solver.state_dict = lambda: dict(last_epoch=solver.last_epoch,
            model=copy.deepcopy(solver.model.state_dict()), optimizer=solver.optimizer.state_dict(),
            ema=dict(updates=solver.ema.updates), scaler=dict(scale=256.),
            lr_scheduler=solver.lr_scheduler.state_dict(), lr_warmup_scheduler=dict(last_step=34744))
        return solver

    def test_declining_ap_keeps_real_optimizer_and_epoch_counters_advancing(self):
        with tempfile.TemporaryDirectory() as directory:
            solver = self.make_loop_solver(directory)
            initial = {key: dict(coco_eval_bbox=[ap]*12) for key, ap in [('ema', .3033), ('raw', .28)]}
            initial_weights = copy.deepcopy(solver.model.state_dict())
            seen_epochs = []

            def train_epoch(model, criterion, loader, optimizer, device, epoch, **kwargs):
                seen_epochs.append(epoch)
                for _ in range(404):
                    optimizer.zero_grad(set_to_none=True)
                    sum(parameter.square().sum() for parameter in model.parameters()).backward()
                    optimizer.step()
                    kwargs['ema'].updates += 1
                return dict(optimizer_updates=404, optimizer_skipped_steps=0)

            solver.evaluate_components = lambda epoch: {
                key: dict(coco_eval_bbox=[initial[key]['coco_eval_bbox'][0]-(epoch-85)*.0001]*12)
                for key in initial}
            with mock.patch.object(self.module, 'train_one_epoch', side_effect=train_epoch), \
                    mock.patch.object(self.module.dist_utils, 'is_main_process', return_value=True), \
                    mock.patch.object(torch.distributed, 'barrier'):
                solver.run_epochs(initial, [1.25e-5, 2.5e-4])
            solver.load_resume_state.assert_not_called()
            self.assertEqual(seen_epochs, list(range(86, 120)))
            self.assertEqual([call.args[0] for call in solver.train_dataloader.set_epoch.call_args_list], seen_epochs)
            self.assertEqual([call.args[0] for call in solver.train_dataloader.sampler.set_epoch.call_args_list], seen_epochs)
            self.assertEqual(solver.last_epoch, 119)
            self.assertEqual(solver.ema.updates, 120*404)
            self.assertEqual({int(state['step']) for state in solver.optimizer.state.values()}, {34731+34*404})
            self.assertEqual([group['lr'] for group in solver.optimizer.param_groups], [1.25e-5, 2.5e-4])
            status = json.loads((Path(directory)/'status.json').read_text())
            self.assertEqual((status['completed_epochs'], status['continued_epochs']), (120, 34))
            self.assertEqual(status['source_outer_completed_epochs'], 101)
            for component in initial:
                checkpoint = torch.load(Path(directory)/f'best_{component}.pth', weights_only=False)
                self.assertEqual(checkpoint['last_epoch'], 85)
                for key, value in initial_weights.items():
                    torch.testing.assert_close(checkpoint['model'][key], value, atol=0, rtol=0)
            last = torch.load(Path(directory)/'last.pth', weights_only=False)
            self.assertEqual(last['last_epoch'], 119)
            self.assertGreater((last['model']['weight']-initial_weights['weight']).abs().sum(), 0)


if __name__ == '__main__':
    unittest.main()
