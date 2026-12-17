import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector
from tools.c_promoted_content_transfer import CPromotedContentTransfer


class PromotedContentTransferTest(unittest.TestCase):
    def test_only_c_new_members_receive_existing_delta(self):
        torch.manual_seed(8)
        model = TinyPoolDetector().requires_grad_(False)
        with CPromotedContentTransfer(model) as context:
            original = model()
            old_pool = dict(context.pool)
            context.enabled = True
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sampling:
                model()
                self.assertEqual(sampling.call_count, 1)
            self.assertTrue(bool(context.promoted_mask.any()))
            self.assertTrue(bool((~context.promoted_mask).any()))
            selected = context.pool['selected_local']
            gather_index = selected[..., None].expand(-1, -1, 16)
            expected_full = (context.pool['memory']+context.pool['boundary_delta']).gather(1, gather_index)
            self.assertTrue(torch.equal(context.new_content[context.promoted_mask], expected_full[context.promoted_mask]))
            self.assertTrue(torch.equal(context.new_content[~context.promoted_mask],
                                        context.original_content[~context.promoted_mask]))
            self.assertFalse(context.output['content'].requires_grad)
            for key, value in old_pool.items():
                self.assertTrue(torch.equal(value, context.pool[key]), key)
            for key, value in context.original_output.items():
                if key != 'content':
                    self.assertIs(value, context.output[key])
            context.enabled = False
            restored = model()
            for key in ('pred_boxes', 'pred_logits'):
                self.assertTrue(torch.equal(original[key], restored[key]))
        self.assertEqual(len(model.frontend._forward_hooks), 0)

    def test_same_selection_has_no_transfer(self):
        torch.manual_seed(8)
        model = TinyPoolDetector().requires_grad_(False)
        with torch.no_grad():
            model.frontend.delta_projection.weight.zero_()
            model.frontend.delta_projection.bias.zero_()
        with CPromotedContentTransfer(model) as context:
            context.enabled = True
            model()
            self.assertEqual(int(context.promoted_mask.sum()), 0)
            self.assertTrue(torch.equal(context.new_content, context.original_content))


if __name__ == '__main__':
    unittest.main()
