import unittest
import torch
from tools.evaluate_c_pair_edges import pair_owner, transfer


class PairTest(unittest.TestCase):
    def test_owner_and_order(self):
        box=torch.tensor([[[.3,.3,.1,.1],[.31,.3,.1,.1],[.32,.3,.1,.1],[.7,.7,.1,.1]]])
        logit=torch.tensor([[[4.,0.],[3.,1.],[2.,1.],[1.,2.]]])
        drop=torch.tensor([[False,True,True,False]])
        donor,keep=pair_owner(box,logit,logit,drop)
        self.assertEqual(donor[0,0],1)
        self.assertEqual(keep.tolist(),[[True,False,False,False]])

    def test_two_estimates_and_bitwise_noop(self):
        old=torch.tensor([[[.3,.3,.2,.2],[.32,.32,.2,.2],[.7,.7,.1,.1]]])
        corr=old.clone()
        corr[0,0]=torch.tensor([.315,.30,.21,.2])
        corr[0,1]=torch.tensor([.31,.32,.22,.2])
        donor=torch.tensor([[1,0,0]])
        keep=torch.tensor([[True,False,False]])
        raw=old.logit()
        d,gate=transfer(raw,old,corr,donor,keep,'donor')
        s,other=transfer(raw,old,corr,donor,keep,'self')
        self.assertTrue(torch.equal(gate,other))
        self.assertEqual(gate[0,0].tolist(),[False,False,True,False])
        self.assertTrue(torch.equal(d[:,1:],raw[:,1:]))
        self.assertTrue(torch.equal(s[:,1:],raw[:,1:]))
        self.assertTrue(torch.allclose(d[0,0].sigmoid(),torch.tensor([.31,.3,.22,.2])))
        self.assertTrue(torch.equal(d[0,0,1::2],raw[0,0,1::2]))


if __name__=='__main__':
    unittest.main()
