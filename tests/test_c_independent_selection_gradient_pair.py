from types import SimpleNamespace
import unittest

import torch

from tools.train_c_independent_selection_gradient_pair import apply_updates, fixed_inputs, check_fixed_inputs


class IndependentSelectionDriverTest(unittest.TestCase):
    def test_empty_task_batch_preserves_adam_momentum_step_and_weights_only_for_task(self):
        parameters = {name: torch.nn.Parameter(torch.tensor(1.)) for name in ('control', 'task_gradient')}
        optimizers = {name: torch.optim.AdamW([parameter], lr=.01, weight_decay=0.)
                      for name, parameter in parameters.items()}
        for name, parameter in parameters.items():
            parameter.grad = torch.ones_like(parameter)
            optimizers[name].step()
        before = {name: value.detach().clone() for name, value in parameters.items()}
        parameters['control'].grad = torch.ones_like(parameters['control'])
        parameters['task_gradient'].grad = torch.zeros_like(parameters['task_gradient'])
        apply_updates(optimizers, dict(control=True, task_gradient=False))
        self.assertFalse(torch.equal(parameters['control'], before['control']))
        self.assertTrue(torch.equal(parameters['task_gradient'], before['task_gradient']))
        self.assertEqual(int(optimizers['control'].state[parameters['control']]['step']), 2)
        self.assertEqual(int(optimizers['task_gradient'].state[parameters['task_gradient']]['step']), 1)

    def test_head_scores_may_change_but_original_c_logits_must_not(self):
        pool = {name: torch.ones(1) for name in ('ids', 'base_logits', 'logits', 'boxes', 'memory', 'coarse_unact')}
        first = SimpleNamespace(original_pool=dict(pool, selection_scores=torch.tensor([1.])),
                                raw_evidence=torch.ones(1, 384), fused_evidence=torch.ones(1, 32))
        second = SimpleNamespace(original_pool=dict(pool, selection_scores=torch.tensor([3.])),
                                 raw_evidence=torch.ones(1, 384), fused_evidence=torch.ones(1, 32))
        snapshot = fixed_inputs(first)
        check_fixed_inputs(snapshot, second)
        second.original_pool['logits'] = torch.zeros(1)
        with self.assertRaisesRegex(RuntimeError, 'logits'):
            check_fixed_inputs(snapshot, second)


if __name__ == '__main__':
    unittest.main()
