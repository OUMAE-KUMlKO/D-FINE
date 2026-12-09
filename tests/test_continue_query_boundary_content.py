import copy
import importlib
import importlib.util
from types import SimpleNamespace
import unittest

import torch


def complete_state():
    model = {f'base.{i}': torch.zeros(1) for i in range(1272)}
    model.update({f'boundary_content.head.{i}': torch.zeros(1) for i in range(12)})
    return dict(last_epoch=79, model=model, ema=dict(module=model.copy(), updates=32320),
        optimizer=dict(state={0: dict(step=torch.tensor(32309.)), 1: dict(step=torch.tensor(32309.))},
                       param_groups=[dict(lr=1.25e-5), dict(lr=2.5e-4)]),
        scaler=dict(scale=256.), lr_scheduler=dict(last_epoch=80),
        lr_warmup_scheduler=dict(last_step=32320, warmup_duration=500))


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.continue_query_boundary_content'),
                             'boundary content continuation is missing')
        self.module = importlib.import_module('tools.continue_query_boundary_content')

    def test_full_epoch80_state_keeps_update_history_and_40_more_epochs(self):
        result = self.module.resume_metadata(complete_state(), 120)
        self.assertEqual((result['start_epoch'], result['end_epoch']), (80, 120))
        self.assertEqual(result['optimizer_updates'], 32309)
        self.assertEqual(result['ema_updates'], 32320)
        self.assertEqual(result['skipped_updates'], 11)
        for change in ('epoch', 'optimizer', 'head', 'counter'):
            state = complete_state()
            if change == 'epoch': state['last_epoch'] = 78
            if change == 'optimizer': del state['optimizer']
            if change == 'head': del state['model']['boundary_content.head.0']
            if change == 'counter': state['optimizer']['state'][1]['step'] += 1
            with self.assertRaises(ValueError): self.module.resume_metadata(state, 120)

    def test_preserves_rates_and_finished_scheduler_without_reset(self):
        parameters = [torch.nn.Parameter(torch.ones(1)), torch.nn.Parameter(torch.ones(1))]
        optimizer = torch.optim.AdamW([dict(params=[parameters[0]], lr=1.25e-5),
                                       dict(params=[parameters[1]], lr=2.5e-4)])
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[500], gamma=.1)
        before = copy.deepcopy(scheduler.state_dict())
        warmup = SimpleNamespace(finished=lambda: True)
        self.assertEqual(self.module.preserve_learning_rates(optimizer, scheduler, warmup), [1.25e-5, 2.5e-4])
        self.assertEqual(scheduler.state_dict(), before)
        warmup.finished = lambda: False
        with self.assertRaises(ValueError): self.module.preserve_learning_rates(optimizer, scheduler, warmup)

    def test_source_reference_uses_new_content_ablation_schema(self):
        values = [float(i)/100 for i in range(12)]
        report = dict(passed=True, component='model', completed_epochs=80, on_metrics=values)
        self.assertEqual(self.module.reference_metrics(report, 'model'), values)
        for key, value in [('passed', False), ('component', 'ema'), ('completed_epochs', 79)]:
            bad = dict(report, **{key: value})
            with self.assertRaises(ValueError): self.module.reference_metrics(bad, 'model')


if __name__ == '__main__':
    unittest.main()
