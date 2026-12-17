import unittest
import torch
from tools.evaluate_c_entrant_value import entry_targets, entrant_features, choose_entries


class EntrantTest(unittest.TestCase):
    def test_thresholds_and_identity(self):
        matrix=torch.tensor([[.82,.2],[.91,.0],[0.,.65]])
        enter=torch.tensor([False,True,True])
        hit,unique=entry_targets(matrix,enter)
        self.assertTrue(torch.allclose(hit,torch.tensor([.9,.4])))
        self.assertTrue(torch.allclose(unique,torch.tensor([.2,.4])))
        self.assertEqual(entry_targets(matrix[:,:0],enter)[1].tolist(),[0.,0.])

    def test_options_and_alignment(self):
        b=torch.tensor([[.1,.2,.1,.1],[.11,.2,.1,.1],[.5,.5,.1,.1],
                        [.49,.5,.1,.1],[.7,.6,.1,.1],[.3,.8,.1,.1]])
        l=torch.tensor([[4.,1.],[3.,1.],[1.,2.],[1.,1.5],[.7,1.],[.3,.1]])
        old=torch.arange(3)
        evidence=torch.ones(6,4,3,32)
        pool=dict(boxes=b,logits=l,base_logits=l,selected_local=old,
                  selected_boundary_evidence=evidence[:3])
        out,options,x=entrant_features(pool,evidence,torch.zeros(36),torch.tensor(0.))
        self.assertEqual(out.tolist(),[False,True,False])
        self.assertEqual(options.tolist(),[4,5])
        self.assertTrue(torch.isfinite(x).all())
        self.assertEqual(choose_entries(old,out,options,torch.tensor([0.,1.])).tolist(),[0,5,2])
        self.assertEqual(choose_entries(old,out,options,torch.tensor([1.,0.])).tolist(),[0,4,2])

    def test_empty(self):
        old=torch.arange(3)
        self.assertTrue(torch.equal(old,choose_entries(old,old<0,old[:0],torch.empty(0))))


if __name__=='__main__':
    unittest.main()
