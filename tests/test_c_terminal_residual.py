import unittest
from types import SimpleNamespace

import torch
from torch import nn

from tools.evaluate_c_terminal_residual import (
    TerminalContext, edge_coords, reference_shift, sample_sides, solve_sides, predict,
)
from src.zoo.dfine.utils import inverse_sigmoid
from test_c_native_score_anchor import TinyPoolDetector


class TerminalTest(unittest.TestCase):
    def test_signed_pixels_and_tiny_boxes(self):
        x=torch.tensor([[[.4,.5,.25,.3],[.8,.2,.001,.002]]]).logit()
        d=torch.tensor([[[1.,2.,-1.,-2.],[4.,-4.,4.,-4.]]])
        self.assertTrue(torch.equal(reference_shift(x,torch.zeros_like(d)),x))
        new=reference_shift(x,d)
        change=edge_coords(new.sigmoid())-edge_coords(x.sigmoid())
        self.assertTrue(torch.allclose(change[0,0],d[0,0],atol=1e-4))
        self.assertTrue(torch.isfinite(new).all() and (new.sigmoid()[...,2:]>0).all())

    def test_real_frontend_and_split(self):
        torch.manual_seed(3)
        m=TinyPoolDetector().eval().requires_grad_(False)
        stage,pre=nn.Identity(),nn.Identity()
        m.backbone=SimpleNamespace(stages=[stage])
        m.decoder=SimpleNamespace(pre_bbox_head=pre)
        raw=torch.randn(1,300,4)
        with TerminalContext(m) as c:
            stage(torch.randn(1,128,40,40))
            m()
            ori=c.orig['boxes_unact'].clone()
            init=c.orig['content'].clone()
            dim=c.orig['pool']['selected_boundary_evidence'].flatten(3).size(-1)
            c.reg['c']=(torch.zeros(4,dim),torch.tensor([1.,2.,-.5,-1.]))
            c.mode='c_early'
            m()
            early=c.result['boxes_unact']
            self.assertFalse(torch.equal(ori,early))
            self.assertTrue(torch.equal(pre(raw),raw))
            c.mode='c_split'
            m()
            self.assertTrue(torch.equal(c.result['boxes_unact'],ori))
            self.assertTrue(torch.equal(c.result['content'],init))
            self.assertIs(c.orig['pool'],c.result['pool'])
            self.assertTrue(torch.allclose(pre(raw)+inverse_sigmoid(ori.sigmoid()),
                                           raw+inverse_sigmoid(early.sigmoid()),atol=1e-6))
        self.assertTrue(torch.equal(pre(raw),raw))

    def test_shallow_resolution_and_mask(self):
        f=torch.arange(16.).view(1,1,4,4)
        grid=torch.tensor([[[[.125,.125],[.375,.375]]]])
        valid=torch.tensor([[[[[True],[False]]]]])
        self.assertEqual(float(sample_sides(f,grid,valid,False)),0.)
        self.assertNotEqual(float(sample_sides(f,grid,valid,True)),0.)
        self.assertEqual(float(sample_sides(f,grid,valid&False,True)),0.)

    def test_four_independent_directions(self):
        x=torch.arange(10.)[:,None,None].expand(-1,4,1)
        y=(x.squeeze(-1)-4.5)*torch.tensor([1.,-1.,.25,-.5])
        z=torch.cat([x,y[...,None],torch.ones_like(x)],-1).double().transpose(0,1)
        inferred=predict(x,solve_sides(z.transpose(1,2)@z))
        self.assertTrue(torch.allclose(inferred,y/1.01,atol=1e-5))


if __name__=='__main__':
    unittest.main()
