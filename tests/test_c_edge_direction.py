import unittest
import torch

from tools.evaluate_c_edge_direction import direction_pair


class DirectionTest(unittest.TestCase):
    def test_polarity_and_direction(self):
        x=torch.tensor([[[[0.,.2,1.]]]]).unsqueeze(-1)
        valid=torch.ones_like(x[...,0],dtype=torch.bool)
        mag,signed=direction_pair(x,valid)
        self.assertGreater(float(signed),0.)
        self.assertTrue(torch.equal(mag,signed))
        self.assertTrue(torch.allclose(direction_pair(1-x,valid)[1],signed))
        self.assertTrue(torch.equal(direction_pair(x.flip(-2),valid)[1],-signed))

    def test_mask_and_cancellation(self):
        x=torch.tensor([[[[0.,0.,1.],[1.,0.,0.],[1.,0.,0.]]]]).unsqueeze(-1)
        valid=torch.ones_like(x[...,0],dtype=torch.bool)
        valid[...,2,0]=False
        mag,signed=direction_pair(x,valid)
        self.assertAlmostEqual(float(mag),1.,places=5)
        self.assertEqual(float(signed),0.)
        self.assertEqual(float(direction_pair(x,valid&False)[0]),0.)
        self.assertEqual(float(direction_pair(x*0,valid)[1]),0.)


if __name__=='__main__':
    unittest.main()
