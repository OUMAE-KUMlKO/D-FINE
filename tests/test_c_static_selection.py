import unittest
import torch
from tools.c_static_selection import StaticSelection
from tools.evaluate_c_coverage_risk import role_features,select_risk


class StaticSelectionTest(unittest.TestCase):
    def test_batched_equivalence(self):
        gen=torch.Generator().manual_seed(7)
        logits=torch.randn(4,40,3,generator=gen)
        base=logits+.2*torch.randn(4,40,3,generator=gen)
        boxes=torch.rand(4,40,4,generator=gen)*.15+.3
        boxes[0,:,2:]=.00001
        old=logits.amax(2).argsort(dim=1,descending=True,stable=True)[:,:16]
        pool=dict(boxes=boxes,logits=logits,base_logits=base,selected_local=old,
                  selected_boundary_evidence=torch.randn(4,16,4,3,32,generator=gen))
        w=torch.randn(36,2,generator=gen)
        b=torch.randn(2,generator=gen)
        policy=StaticSelection(w[:,0],b[0])
        observed=policy(pool)
        wanted=[]
        for j in range(len(old)):
            slots,x,add=role_features({k:v[j] for k,v in pool.items()})
            wanted.append(select_risk(old[j],slots,add,(x@w+b)[:,0]))
        self.assertTrue(torch.equal(observed,torch.stack(wanted)))
        self.assertTrue(torch.equal(observed[0],old[0]))
        self.assertTrue((observed[1:]!=old[1:]).any())
        self.assertFalse(observed.requires_grad)

    def test_rank_ties_and_distinct_slots(self):
        b=torch.tensor([[[.1,.2,.1,.1],[.11,.2,.1,.1],[.09,.2,.1,.1],
                         [.7,.6,.1,.1],[.3,.3,.1,.1],[.5,.1,.1,.1]]])
        l=torch.tensor([[[4.,1.],[3.,1.],[2.,1.],[.7,1.],[.7,1.],[.5,.1]]])
        p=dict(boxes=b,logits=l,base_logits=l,selected_local=torch.arange(3)[None],
               selected_boundary_evidence=torch.ones(1,3,4,3,32))
        self.assertEqual(StaticSelection(torch.zeros(36),torch.zeros(()))(p).tolist(),[[0,3,4]])


if __name__=='__main__':
    unittest.main()
