import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector
from test_c_qualified_missed_ranking import ranking_case


class QualifiedSwapOracleTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable: CPU Hungarian indices with CUDA tensors regression')
    def test_cuda_inputs_with_cpu_hungarian_indices_match_cpu_swaps(self):
        from tools.diagnose_c_qualified_swap_oracle import plan_qualified_swaps
        pool, output, targets, indices = ranking_case()
        expected, expected_swaps = plan_qualified_swaps(pool, output, targets, indices, [False])
        gpu_pool = {key: value.cuda() for key, value in pool.items()}
        gpu_output = {key: value.cuda() for key, value in output.items()}
        gpu_targets = [{key: value.cuda() for key, value in target.items()} for target in targets]
        self.assertTrue(all(value.device.type == 'cpu' for pair in indices for value in pair))
        actual, actual_swaps = plan_qualified_swaps(gpu_pool, gpu_output, gpu_targets, indices, [False])
        self.assertTrue(torch.equal(actual.cpu(), expected))
        for key in expected_swaps[0]:
            self.assertTrue(torch.equal(actual_swaps[0][key].cpu(), expected_swaps[0][key]), key)

    def test_qualified_one_to_one_swaps_keep_slots_and_protected_queries(self):
        from tools.diagnose_c_qualified_swap_oracle import plan_qualified_swaps
        pool, output, targets, indices = ranking_case()
        selected, swaps = plan_qualified_swaps(pool, output, targets, indices, [False])
        self.assertEqual(selected.tolist(), [[9, 0, 5, 6, 2]])
        self.assertEqual(swaps[0]['positive_pool'].tolist(), [5, 0])
        self.assertEqual(swaps[0]['negative_pool'].tolist(), [8, 7])
        self.assertEqual(swaps[0]['slots'].tolist(), [2, 1])
        self.assertEqual(swaps[0]['gt_indices'].tolist(), [5, 0])
        self.assertEqual(len(selected[0].unique()), 5)
        padded, padded_swaps = plan_qualified_swaps(pool, output, targets, indices, [True])
        self.assertTrue(torch.equal(padded, pool['selected_local']))
        self.assertEqual(padded_swaps[0]['slots'].numel(), 0)
        output['pred_boxes'][0, :2] = targets[0]['boxes'][4]
        limited, limited_swaps = plan_qualified_swaps(pool, output, targets, indices, [False])
        self.assertEqual(limited_swaps[0]['positive_pool'].tolist(), [5])
        self.assertEqual(len(limited[0].unique()), 5)

    def test_prepend_regathers_q_evidence_zero_identity_and_native_sampling(self):
        from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext
        torch.manual_seed(5)
        model = TinyPoolDetector().requires_grad_(False)
        observed = []
        observer = model.frontend.register_forward_hook(
            lambda _module, _args, output: observed.append(output['pool']['selected_boundary_evidence']))
        with QualifiedSwapContext(model) as context, torch.no_grad():
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                original = model()
                pool, raw = context.pool, context.raw_evidence
                context.selected_override = pool['selected_local'].clone()
                unchanged = model()
                for key in ('pred_boxes', 'pred_logits'):
                    self.assertTrue(torch.equal(original[key], unchanged[key]))
                mask = torch.ones(400, dtype=torch.bool)
                mask[pool['selected_local'][0]] = False
                replacement = torch.where(mask)[0][0]
                context.selected_override[0, 0] = replacement
                model()
                self.assertEqual(sampling.call_count, 3)
            selected = context.pool['selected_local']
            expected = raw.gather(1, selected[..., None].expand(-1, -1, raw.shape[-1])).reshape(1, 300, 4, 3, 4)
            self.assertTrue(torch.equal(observed[-1], expected))
            self.assertTrue(torch.equal(context.pool['logits'], pool['logits']))
            self.assertTrue(torch.equal(context.pool['boxes'], pool['boxes']))
            self.assertTrue(torch.equal(context.raw_evidence, raw))
            self.assertTrue(torch.equal(context.output['content'][:, 1:], context.original_output['content'][:, 1:]))
            self.assertFalse(context.output['content'].requires_grad)
            self.assertFalse(context.output['boxes_unact'].requires_grad)
            self.assertEqual(len(selected[0].unique()), 300)
        observer.remove()
        self.assertEqual(len(model.frontend._forward_hooks), 0)

    def test_unsupported_spatial_export_is_rejected(self):
        from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext
        model = TinyPoolDetector()
        model.frontend.export_boundary_spatial = True
        with self.assertRaisesRegex(ValueError, 'spatial'):
            QualifiedSwapContext(model)


if __name__ == '__main__':
    unittest.main()
