import torch, unittest
from tools.c_joint_direct import clip_detector, check_projection_group
from types import SimpleNamespace

class Direct(unittest.TestCase):
    def test_independent_clip(self):
        p,q=[torch.nn.Parameter(torch.zeros(1)) for i in range(2)]
        p.grad=torch.tensor([3.])
        q.grad=torch.tensor([.05])
        opt=SimpleNamespace(param_groups=[dict(params=[p]),dict(params=[q],c_projection=True)])
        clip_detector(opt,.1)
        self.assertAlmostEqual(p.grad.item(),.1,places=6)
        self.assertAlmostEqual(q.grad.item(),.05,places=6)
    def test_projection_group(self):
        c=torch.nn.Conv2d(256,32,1)
        m=SimpleNamespace(frontend=SimpleNamespace(projection=c))
        opt=SimpleNamespace(param_groups=[dict(params=list(c.parameters()),initial_lr=5e-5,c_projection=True)])
        check_projection_group(m,opt)
        opt.param_groups[0]['initial_lr']=.00025
        with self.assertRaises(ValueError):check_projection_group(m,opt)
