import unittest

import torch

from tools.c_box_vote import vote


class VoteTest(unittest.TestCase):
    def test_unique_assignment_and_unmodified_isolated_query(self):
        x = torch.tensor([[[.2,.3,.2,.2], [.24,.3,.2,.2], [.21,.3,.2,.2], [.9,.9,.1,.1]]])
        logits = torch.zeros(1,4,3)
        s = torch.tensor([[1,0]])
        result, count = vote(x, logits, logits, s)
        self.assertEqual(count.tolist(), [[0,1]])
        self.assertTrue(torch.equal(x[:,1], result[:,0]))
        self.assertTrue(torch.allclose(result[:,1], (x[:,0]+x[:,2])/2))

    def test_weight_uses_owner_class_and_excludes_selected(self):
        x = torch.tensor([[[.2,.3,.2,.2], [.22,.3,.2,.2], [.24,.3,.2,.2]]])
        c = torch.tensor([[[0.,3.],[3.,0.],[0.,2.]]])
        weights = torch.tensor([[[0.,0.],[4.,-1.],[1.,0.]]])
        result, count = vote(x,c,weights,torch.tensor([[0]]))
        expected = (x * weights[:,:,1:].sigmoid()).sum(1) / weights[:,:,1:].sigmoid().sum(1)
        self.assertTrue(torch.allclose(result[:,0],expected))
        self.assertEqual(count.item(),2)
        result,count = vote(x,c,weights,torch.tensor([[1,2,0]]))
        self.assertTrue(torch.equal(result, x[:,[1,2,0]]))
        self.assertEqual(count.sum().item(),0)


if __name__ == '__main__':
    unittest.main()
