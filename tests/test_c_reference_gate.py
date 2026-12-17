import unittest
import torch

from types import SimpleNamespace
from test_c_native_score_anchor import TinyPoolDetector
from tools.evaluate_c_reference_gate import Gate, CoarseBoundaryGeometryHead, fit, moments, score, swap, utility


class GateTest(unittest.TestCase):
    def test_moments_and_constant_channel(self):
        x=torch.tensor([[1.,5.],[2.,5.],[3.,5.],[4.,5.]])
        y=torch.tensor([-.6,-.2,.2,.6])
        acc=moments(x[:2],y[:2])+moments(x[2:],y[2:])
        pred=score(x,fit(acc))
        self.assertTrue(torch.isfinite(pred).all())
        self.assertTrue(torch.equal(pred>0,y>0))
        self.assertTrue(torch.allclose(pred,y/1.01,atol=1e-5))

    def test_swap_preserves_budget_by_image(self):
        boxes=torch.tensor([[[0.,0.,1.,1.],[0.,0.,3.,2.],[0.,0.,1.,2.],[0.,0.,1.,4.]]])
        mask=torch.tensor([[True,True,False,False]])
        self.assertTrue(torch.equal(swap(mask,boxes),~mask))

    def test_target_uses_same_owner(self):
        truth=torch.tensor([[.2,.2,.1,.1],[.7,.7,.2,.2]])
        old=torch.cat([truth,truth[:1]+.2])
        new=old.clone()
        new[0]=truth[1]
        valid,y=utility(old,new,truth)
        self.assertEqual(valid.tolist(),[True,True,False])
        self.assertAlmostEqual(float(y[0]),-1.,places=5)
        self.assertEqual(float(y[1]),0.)

    @torch.no_grad()
    def test_real_frontend_reference_only(self):
        torch.manual_seed(5)
        model=TinyPoolDetector().requires_grad_(False)
        model.decoder=SimpleNamespace(enc_bbox_head=model.bbox)
        head=CoarseBoundaryGeometryHead(4).requires_grad_(False)
        head.readout.bias.fill_(.25)
        with Gate(model,head) as ctx:
            ctx.begin('off')
            model()
            source=ctx.original_output
            ctx.begin('full')
            model()
            changed=ctx.output['boxes_unact']
            self.assertFalse(torch.equal(changed,source['boxes_unact']))
            for bias,want in ((-1.,source['boxes_unact']),(1.,changed)):
                ctx.reg=(torch.zeros(ctx.x.size(-1)),torch.tensor(bias))
                ctx.begin('learned')
                model()
                self.assertTrue(torch.equal(ctx.output['boxes_unact'],want))
                self.assertTrue(torch.equal(ctx.output['content'],source['content']))
                self.assertIs(ctx.output['pool'],ctx.original_pool)


if __name__=='__main__':
    unittest.main()
