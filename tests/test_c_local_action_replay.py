import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector
from tools.c_quality_rank_head import install_quality_rank_head


def make_model():
    torch.manual_seed(5)
    model = TinyPoolDetector()
    head = install_quality_rank_head(model, mode='joint_mlp')
    model.requires_grad_(False)
    return model, head


class LocalActionReplayTest(unittest.TestCase):
    def test_zero_head_all_modes_match_and_original_disables_head(self):
        from tools.c_local_action_replay import LocalActionReplayContext
        model, head = make_model()
        head.enabled = False
        baseline = model()
        with LocalActionReplayContext(model, mode='original') as context:
            for mode in ('original', 'global', 'local'):
                context.mode = mode
                current = model()
                for key in ('pred_logits', 'pred_boxes'):
                    self.assertTrue(torch.equal(baseline[key], current[key]), (mode, key))
                self.assertTrue(torch.equal(context.source_selected, context.actual_selected))
                self.assertTrue(torch.equal(context.source_selected_ids, context.actual_selected_ids))
                if mode == 'original':
                    self.assertFalse(head.enabled)
                    self.assertIsNone(context.learned_scores)
                else:
                    self.assertTrue(head.enabled)
                    self.assertTrue(torch.equal(context.learned_scores, context.base_scores))
            self.assertEqual(int(context.accepted.sum()), 0)
            self.assertEqual(context.retained_count.tolist(), [300])
        self.assertFalse(head.enabled)
        self.assertEqual(len(model.frontend._forward_hooks), 0)
        self.assertEqual(len(head._forward_hooks), 0)

    def test_learned_preference_swaps_one_complete_tuple_without_sampling(self):
        from tools.c_local_action_replay import LocalActionReplayContext
        model, head = make_model()
        arguments = []
        capture = head.register_forward_pre_hook(lambda _module,args:arguments.append(args))
        with LocalActionReplayContext(model, mode='local') as context, torch.no_grad():
            model()
            pair = {key:value.clone() for key,value in context.pairs.items()}
            self.assertEqual(pair['batch_indices'].numel(), 1)
            base, fused, memory = arguments[-1]
            hidden = head.projection[1](head.projection[0](torch.cat((fused, head.memory_norm(memory)), -1)))
            incoming, outgoing = int(pair['in_pool_indices'][0]), int(pair['out_pool_indices'][0])
            difference = hidden[0, incoming]-hidden[0, outgoing]
            gain = (float(base[0, outgoing]-base[0, incoming])+1)/float(difference.square().sum())
            head.projection[-1].weight.copy_((difference*gain)[None])
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                model()
                self.assertEqual(sampling.call_count, 1)
            self.assertEqual(context.accepted.tolist(), [True])
            self.assertEqual(context.retained_count.tolist(), [299])
            self.assertTrue(context.retained_tuple_exact)
            self.assertEqual(int((context.actual_selected!=context.source_selected).sum()), 1)
            self.assertEqual(int(context.actual_selected[0, 299]), incoming)
            self.assertTrue(torch.equal(context.pool['selection_scores'], context.base_scores))
            self.assertGreater(float(context.learned_scores[0, incoming]), float(context.learned_scores[0, outgoing]))
            for key in ('content', 'boxes_unact'):
                self.assertTrue(torch.equal(context.output[key][:, :299], context.original_output[key][:, :299]))
                self.assertFalse(context.output[key].requires_grad)
            expected = context.raw_evidence.gather(1, context.actual_selected[..., None].expand(-1, -1, 48))
            self.assertTrue(torch.equal(expected, context.pool['selected_boundary_evidence'].flatten(2)))
            self.assertTrue(torch.equal(context.pool['selected_boundary_evidence'][:, :299],
                                        context.original_pool['selected_boundary_evidence'][:, :299]))
        capture.remove()

    def test_global_mode_preserves_direct_head_ranking_semantics(self):
        from tools.c_local_action_replay import LocalActionReplayContext
        model, head = make_model()
        with torch.no_grad():
            head.projection[-1].weight.copy_(torch.linspace(-10., 10., 32)[None])
        direct = model()
        direct_pool = model.last_pool
        with LocalActionReplayContext(model, mode='global') as context:
            replay = model()
            for key in ('pred_logits', 'pred_boxes'):
                self.assertTrue(torch.equal(direct[key], replay[key]), key)
            for key,value in direct_pool.items():
                self.assertTrue(torch.equal(value, context.pool[key]), key)
            self.assertTrue(torch.equal(context.global_selected, context.actual_selected))
            self.assertTrue(torch.equal(context.learned_scores, context.pool['selection_scores']))
            self.assertFalse(torch.equal(context.source_selected, context.actual_selected))

    def test_exact_score_tie_and_no_pair_keep_native_selection(self):
        from tools.c_local_action_replay import LocalActionReplayContext
        model, head = make_model()
        force_tie = head.register_forward_hook(lambda _module,_args,result:torch.zeros_like(result))
        with LocalActionReplayContext(model, mode='local') as context:
            model()
            self.assertEqual(context.pairs['batch_indices'].numel(), 1)
            self.assertEqual(context.accepted.tolist(), [False])
            self.assertTrue(torch.equal(context.actual_selected, context.source_selected))
            self.assertEqual(context.retained_count.tolist(), [300])
        force_tie.remove()
        model.frontend.pool_size = 300
        with LocalActionReplayContext(model, mode='local') as context:
            model()
            self.assertEqual(context.pairs['batch_indices'].numel(), 0)
            self.assertTrue(torch.equal(context.actual_selected, context.source_selected))
            self.assertEqual(context.retained_count.tolist(), [300])


if __name__ == '__main__':
    unittest.main()
