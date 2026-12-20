import unittest
import torch
from tools.c_claim_rank import claim_delta,load_claim_rank,claim_rank

class ClaimRank(unittest.TestCase):
    def test_equal_to_seven_terms(self):
        torch.manual_seed(41)
        b=torch.rand(2,37,4)
        b[:,2:4]=b[:,0:2]
        z=torch.randn(2,37,10)
        w=load_claim_rank('cpu')
        from tools.c_static_selection import _overlap
        a=((_overlap(b,37)-.5)*2).clamp(0,1)[:,:,:,None]
        lo,hi=z[:,:,None],z[:,None]
        g=a*(hi>lo)
        v=z-z.amax(-1,keepdim=True)
        x=torch.stack([g.amax(2),(g*hi.sigmoid()).amax(2),(g*(hi-lo).abs().tanh()).amax(2),
                       (g*lo.sigmoid()).amax(2),(g*hi.sigmoid()).amax(2),(g*v[:,:,None].exp()).amax(2),
                       (g*v[:,None].exp()).amax(2)],-1)
        self.assertTrue(torch.allclose(x@w,claim_delta(b,z,w),atol=2e-6))
        self.assertTrue(torch.equal(claim_delta(b[:,:1],z[:,:1],w),torch.zeros_like(z[:,:1])))
    def test_hook_after_prior(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p=torch.nn.Parameter(torch.tensor(0.))
            def forward(self,v):
                return v
        m=Model().eval()
        out=dict(pred_boxes=torch.ones(1,2,4)*.5,pred_logits=torch.tensor([[[.3,-1.],[1.,-2.]]]))
        with m.register_forward_hook(lambda m,a,o:dict(o,pred_logits=o['pred_logits']+.4)),claim_rank(m):
            r=m(out)
            shifted=out['pred_logits']+.4
            self.assertIs(r['pred_boxes'],out['pred_boxes'])
            self.assertTrue(torch.equal(r['pred_logits'],shifted+claim_delta(out['pred_boxes'],shifted,load_claim_rank('cpu'))))
        self.assertIs(m(out),out)
