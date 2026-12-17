import unittest
import torch
from tools.evaluate_c_reference_paths import decode_bias, movement_report
from src.zoo.dfine.utils import inverse_sigmoid


class PathTest(unittest.TestCase):
    def test_coordinate_identity_at_fixed_head_prediction(self):
        a=torch.tensor([[-10.,.2,.1,-3.],[.5,-.5,-2.,-1.]])
        b=a+torch.tensor([-.7,.9,.2,-.4])
        prediction=torch.tensor([.4,.1,.3,-.2])
        for mode,reference,wanted in [('attention',b,a),('coordinate',a,b)]:
            observed=prediction+decode_bias(a,b,mode)+inverse_sigmoid(reference.sigmoid())
            expected=prediction+inverse_sigmoid(wanted.sigmoid())
            self.assertTrue(torch.allclose(observed,expected,atol=1e-6))
            self.assertEqual(int(decode_bias(a,a,mode).count_nonzero()),0)

    def test_opposing_paths(self):
        x=torch.tensor([[.3,.3,.2,.2]])
        y=x+torch.tensor([[.001,0.,0.,0.]])
        stats=movement_report(x,y,x,2*x-y,2*y-x,y,y)
        self.assertAlmostEqual(stats['path_cosine'],-1.,places=5)
        self.assertAlmostEqual(stats['joint']['projected_response'],1.,places=4)
        self.assertLess(stats['nonadditive_rms_px'],1e-4)


if __name__=='__main__':
    unittest.main()
