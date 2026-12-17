import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector


class ScoreContentTransferTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.model = TinyPoolDetector().eval().requires_grad_(False)

    def test_off_is_exact_and_context_cleanup_restores_hooks_without_state(self):
        from tools.c_score_content_transfer import CScoreContentTransfer
        expected = self.model()
        state_keys = tuple(self.model.state_dict())
        with CScoreContentTransfer(self.model) as context:
            self.assertFalse(context.enabled)
            actual = self.model()
            self.assertIs(context.output, context.original_output)
            self.assertIs(context.new_content, context.original_content)
            for key in ('pred_logits', 'pred_boxes'):
                self.assertTrue(torch.equal(expected[key], actual[key]))
        self.assertIsNone(context.pool)
        self.assertEqual(len(self.model.frontend._forward_hooks), 0)
        self.assertEqual(len(self.model.frontend._forward_pre_hooks), 0)
        self.assertEqual(state_keys, tuple(self.model.state_dict()))

    def test_on_only_changes_content_before_existing_hooks_with_one_sampling(self):
        from tools.c_score_content_transfer import CScoreContentTransfer
        observed = []
        observer = self.model.frontend.register_forward_hook(
            lambda _module, _args, output: observed.append(output))
        with CScoreContentTransfer(self.model) as context:
            context.enabled = True
            score_calls = []
            score_observer = self.model.score.register_forward_hook(
                lambda _module, _args, _output: score_calls.append(1))
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                self.model()
                self.assertEqual(sampling.call_count, 1)
            score_observer.remove()
            self.assertEqual(len(score_calls), 1)
            original, current, pool = context.original_output, context.output, context.pool
            selected = pool['selected_local']
            indices = selected[..., None].expand(-1, -1, pool['memory'].shape[-1])
            expected = (pool['memory']+pool['boundary_delta']).gather(1, indices).detach()
            self.assertTrue(torch.equal(current['content'], expected))
            self.assertFalse(torch.equal(original['content'], current['content']))
            self.assertIs(observed[-1]['content'], current['content'])
            self.assertIs(current['pool'], original['pool'])
            for key in original:
                if key != 'content':
                    self.assertIs(current[key], original[key], key)
            self.assertFalse(current['content'].requires_grad)
            self.assertFalse(current['boxes_unact'].requires_grad)
            scored = self.model.score(pool['memory']+pool['boundary_delta'])
            self.assertTrue(torch.allclose(scored, pool['logits'], atol=1e-5, rtol=1e-5))
            self.assertEqual(context.last_stats['score_feature_max_abs_error'], float((scored-pool['logits']).abs().max()))
            memory = pool['memory'].gather(1, indices).flatten(1)
            delta = pool['boundary_delta'].gather(1, indices).flatten(1)
            self.assertTrue(torch.allclose(context.last_stats['selected_delta_memory_l2_ratio'],
                                            delta.norm(dim=1)/memory.norm(dim=1)))
            self.assertTrue(torch.allclose(context.last_stats['selected_delta_memory_cosine'],
                                            F.cosine_similarity(delta, memory, dim=1)))
            self.assertTrue(torch.allclose(context.last_stats['selected_original_transferred_content_cosine'],
                                            F.cosine_similarity(memory, memory + delta, dim=1)))
            context.enabled = False
            self.model()
            self.assertIs(context.output, context.original_output)
        observer.remove()

    def test_zero_delta_identity_and_content_detach_with_live_original_graph(self):
        from tools.c_score_content_transfer import CScoreContentTransfer
        self.model.requires_grad_(True)
        with torch.no_grad():
            self.model.frontend.delta_projection.weight.zero_()
            self.model.frontend.delta_projection.bias.zero_()
        with CScoreContentTransfer(self.model) as context:
            context.enabled = True
            self.model()
            self.assertTrue(context.pool['memory'].requires_grad)
            self.assertTrue(context.output['enc_logits'].requires_grad)
            self.assertFalse(context.output['content'].requires_grad)
            self.assertFalse(context.output['boxes_unact'].requires_grad)
            self.assertTrue(torch.equal(context.new_content, context.original_content))
            self.assertTrue(torch.equal(context.last_stats['selected_delta_memory_l2_ratio'], torch.zeros(1)))
            self.assertTrue(torch.equal(context.last_stats['selected_delta_memory_cosine'], torch.zeros(1)))


if __name__ == '__main__':
    unittest.main()
