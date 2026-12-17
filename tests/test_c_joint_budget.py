import unittest
import torch
from tools.evaluate_c_joint_budget import joint


class JointTest(unittest.TestCase):
    def test_order_and_same_outgoing(self):
        old=torch.arange(4)
        got=joint(old,torch.tensor([0,2,3]),torch.tensor([.91,.05,.12]),
                  torch.tensor([4,5,6,7]),torch.tensor([.1,.3,.2,.05]))
        self.assertEqual(got['joint'].tolist(),[0,1,5,6])
        self.assertEqual(got['order'].tolist(),[0,1,4,5])

    def test_can_take_more_or_none(self):
        orig=torch.arange(3)
        extra=torch.tensor([3,4])
        for score,n in [(.2,2),(.1,0),(.01,0)]:
            res=joint(orig,orig,torch.full((3,),.1),extra,torch.full((2,),score))
            self.assertEqual(int((res['joint']!=orig).sum()),n)
        res=joint(orig,orig,torch.ones(3),extra[:0],torch.empty(0))
        self.assertTrue(torch.equal(res['joint'],orig))


if __name__=='__main__':
    unittest.main()
