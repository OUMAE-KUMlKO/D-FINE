from types import SimpleNamespace
import unittest

import torch

from tools.train_c_local_selection_gradient_pair import fixed_inputs, check_fixed_inputs, logit_gradients


class LocalSelectionDriverTest(unittest.TestCase):
    def test_logit_inspection_stops_before_shared_parameter_hooks(self):
        parameter = torch.nn.Parameter(torch.tensor(2.))
        calls = []
        parameter.register_hook(lambda gradient: calls.append(gradient.clone()))
        logits = parameter * torch.tensor([1., 3.])
        pool_loss, task_loss = logits.square().sum(), -logits.sum()
        first, second = logit_gradients(pool_loss, task_loss, logits)
        torch.testing.assert_close(first, 2*logits.detach())
        torch.testing.assert_close(second, -torch.ones_like(logits))
        self.assertEqual(calls, [])
        self.assertIsNone(parameter.grad)
        (pool_loss+task_loss).backward()
        self.assertEqual(len(calls), 1)
        self.assertEqual(float(parameter.grad), 36.)

    def test_paired_check_allows_learned_scores_and_selection_to_differ(self):
        names = ('ids', 'base_logits', 'boxes', 'memory', 'coarse_unact')
        original = {name: torch.ones(1) for name in names}
        first = SimpleNamespace(original_pool=dict(original, logits=torch.tensor([1.]),
                                                   selected_local=torch.tensor([0])),
                                raw_evidence=torch.ones(1, 384))
        second = SimpleNamespace(original_pool=dict(original, logits=torch.tensor([2.]),
                                                    selected_local=torch.tensor([3])),
                                 raw_evidence=torch.ones(1, 384))
        snapshot = fixed_inputs(first)
        check_fixed_inputs(snapshot, second)
        second.original_pool['boxes'] = torch.zeros(1)
        with self.assertRaisesRegex(RuntimeError, 'boxes'):
            check_fixed_inputs(snapshot, second)


if __name__ == '__main__':
    unittest.main()
