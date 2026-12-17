import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector
from tools.c_coarse_boundary_geometry import CoarseBoundaryGeometryHead
from tools.evaluate_c_edge_readout import EdgeReadout, swap_by_area


class TestEdgeReadout(unittest.TestCase):
    def test_area_swap_keeps_own_base(self):
        x = torch.tensor([[[.2,.3,.5,.2], [.3,.2,.4,.9], [.5,.2,.1,.3], [.1,.3,.3,.8]]])
        d = torch.arange(4).reshape(1,4,1)*.01
        self.assertTrue(torch.allclose(swap_by_area(x, x+d), x+d[:,[2,3,0,1]]))

    def test_real_frontend_selection_and_zero_shift(self):
        torch.manual_seed(7)
        model = TinyPoolDetector().requires_grad_(False)
        head = CoarseBoundaryGeometryHead(evidence_dim=4).requires_grad_(False)
        base = model()
        with EdgeReadout(model, head, 'aligned') as ctx:
            same = model()
            self.assertTrue(torch.equal(base['pred_logits'], same['pred_logits']))
            self.assertTrue(torch.equal(ctx.actual_scores, ctx.pool['logits'].amax(-1)))
            head.readout.bias.copy_(torch.tensor([.7,-.5,.5,-.3]))
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as calls:
                model()
                self.assertEqual(calls.call_count, 2)
            self.assertEqual(ctx.projections, 1)
            selected = ctx.pool['selected_local']
            self.assertTrue(torch.equal(selected, ctx.actual_scores.argsort(dim=1,descending=True,stable=True)[:,:300]))
            self.assertFalse(torch.equal(ctx.original_pool['selected_local'], selected))
            for field, pool_field in [('content','memory'), ('boxes_unact','coarse_unact')]:
                self.assertTrue(torch.equal(ctx.output[field], ctx.pool[pool_field][:,selected[0]]))
            self.assertTrue(torch.equal(ctx.pool['selected_boundary_evidence'].flatten(2),
                                        ctx.raw_evidence[:,selected[0]]))
            self.assertTrue(torch.equal(ctx.pool['boxes'], ctx.original_pool['boxes']))
            self.assertTrue(torch.equal(ctx.pool['logits'], ctx.original_pool['logits']))
        self.assertTrue(torch.equal(base['pred_logits'], model()['pred_logits']))


if __name__ == '__main__':
    unittest.main()
