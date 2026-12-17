import itertools
import unittest
from unittest.mock import patch

import torch

from tools.train_c_reference_response import ARMS, ReferenceContext, projected_gradient, step_pair, H
from tools.c_coarse_boundary_geometry import CoarseBoundaryGeometryHead
from test_c_native_score_anchor import TinyPoolDetector


class TestReferenceResponse(unittest.TestCase):
    def test_linear_transfer_averaged_over_directions(self):
        d = torch.tensor(list(itertools.product([-1.,1.], repeat=4)))
        g = torch.tensor([.2,.5,-.1,.6]).expand_as(d)
        m = torch.arange(16).reshape(4,4).float()/10
        f = (H*d) @ m
        actual = projected_gradient(g,f,-f,d).mean(0)
        self.assertTrue(torch.allclose(actual,m@g[0],atol=1e-6))

    def test_probe_changes_only_reference_and_is_cleared(self):
        torch.manual_seed(3)
        model=TinyPoolDetector().requires_grad_(False)
        head=CoarseBoundaryGeometryHead(4)
        with ReferenceContext(model,head) as ctx:
            model()
            orig=ctx.original
            self.assertTrue(torch.equal(orig['boxes_unact'],ctx.result['boxes_unact']))
            ctx.perturb=H*torch.ones_like(orig['boxes_unact'])
            model()
            self.assertFalse(torch.equal(orig['boxes_unact'],ctx.result['boxes_unact']))
            for key in ('content','enc_logits','enc_boxes'):
                self.assertTrue(torch.equal(orig[key],ctx.result[key]))
            self.assertIs(ctx.original['pool'],ctx.result['pool'])
            self.assertFalse(ctx.result['boxes_unact'].requires_grad)
            self.assertLessEqual(float(ctx.geometry['actual_delta_pixels'].abs().max()),.501)
        self.assertFalse(head.readout._forward_hooks)

    def test_paired_step_keeps_geometry_module_separate_from_parallel_linear(self):
        torch.manual_seed(5)
        model=TinyPoolDetector().requires_grad_(False)
        heads={a:CoarseBoundaryGeometryHead(4) for a in ARMS}
        parallel={a:torch.nn.DataParallel(h.readout) for a,h in heads.items()}
        opts={a:torch.optim.AdamW(h.parameters(),lr=.0001) for a,h in heads.items()}
        def forward(model,images,inspect):
            # Use the real C frontend and expose the live reference as a simple decoder.
            capture={}
            hook=model.frontend.register_forward_hook(lambda m,x,y:capture.update(y))
            try:
                out=model()
                out['pred_boxes']=capture['boxes_unact'].sigmoid().square()
                return out,None
            finally:
                hook.remove()
        import tools.train_c_reference_response as runner
        with patch.object(runner,'model_forward',forward), patch.object(torch.distributed,'all_reduce'), \
             patch.object(runner.dist_utils,'get_world_size',return_value=1), \
             patch.object(runner,'box_gradient',return_value=(1.,torch.ones(1,300,4))):
            report=step_pair(model,heads,parallel,opts,torch.zeros(1),[dict(labels=[0])],None,0,True)
        for arm in ARMS:
            self.assertGreater(report['arms'][arm]['grad_norm'],0.)
            self.assertTrue(heads[arm].readout.weight.count_nonzero())


if __name__ == '__main__':
    unittest.main()
