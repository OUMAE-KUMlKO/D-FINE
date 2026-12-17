import unittest
import torch
from tools.evaluate_c_coverage_risk import role_features, targets_after, fit_logistic, select_risk


class CoverageRiskTest(unittest.TestCase):
    def test_transfer(self):
        # Two old slots. The first has an exclusive hit, which the second recovers after removal.
        old=torch.tensor([[.81,.0],[.43,.82]])
        new=torch.tensor([[.0,.0],[.91,.82]])
        s,r=targets_after(old,new,torch.tensor([True,False]))
        self.assertAlmostEqual(s.item(),.7,places=5)
        self.assertEqual(r.item(),0.)
        a,b=targets_after(old[:,:0],new[:,:0],torch.tensor([True,False]))
        self.assertTrue(torch.equal(a,b) and not a.any())

    def test_group_and_order(self):
        b=torch.tensor([[.1,.2,.1,.1],[.11,.2,.1,.1],[.09,.2,.1,.1],
                        [.7,.6,.1,.1],[.4,.2,.1,.1]])
        l=torch.tensor([[4.,1.],[3.,1.],[2.,1.],[.7,1.],[.6,.8]])
        pool=dict(boxes=b,logits=l,base_logits=l,selected_local=torch.arange(3),
                  selected_boundary_evidence=torch.ones(3,4,3,32))
        slots,x,add=role_features(pool)
        self.assertEqual(slots.tolist(),[1,2])
        self.assertEqual(add.tolist(),[3,4])
        self.assertTrue(torch.isfinite(x).all())
        picked=select_risk(torch.arange(3),slots,add[:1],torch.tensor([.2,.1]))
        self.assertEqual(picked.tolist(),[0,1,3])

    def test_two_targets(self):
        x=torch.tensor([[0.,1.],[1.,1.],[0.,1.],[1.,1.]])
        y=torch.tensor([[.02,.7],[.75,.1],[.02,.7],[.75,.1]])
        w,b=fit_logistic(x,y)
        p=(x@w+b).sigmoid()
        self.assertTrue(torch.allclose(p,y,atol=.015))
        self.assertTrue(torch.isfinite(w).all())


if __name__=='__main__':
    unittest.main()
