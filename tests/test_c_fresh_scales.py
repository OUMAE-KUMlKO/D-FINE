import unittest
from types import SimpleNamespace
import torch
from tools.c_level_query_prior import query_features, admission_pool, load_query_prior
from tools.c_level_selection import LevelSelection
from tools.train_c_level_stage2 import LevelContext

class ScaleTest(unittest.TestCase):
    def test_level_cutoffs_and_pixel_features(self):
        for size in range(480,801,32):
            k=(size//8)**2
            ids=torch.tensor([[k-1,k,k+k//4-1,k+k//4]])
            p=dict(image_size=size,ids=ids,base_logits=torch.ones(1,4,2),selected_local=torch.arange(4)[None],
                   boxes=torch.tensor([.5,.5,8./size,16./size]).repeat(1,4,1))
            z=query_features(p)
            self.assertEqual(z[0,:,4:].tolist(),[[0,0],[1,0],[1,0],[1,1]])
            self.assertTrue(torch.allclose(z[0,:,2:4].exp(),torch.tensor([8.,16.]).expand(4,2)))
    def test_rescaled_selection_and_q_gradient(self):
        torch.manual_seed(5)
        n=1200
        old=torch.arange(300)[None]
        logits=torch.randn(1,n,10)
        boxes=torch.rand(1,n,4)*.12+.35
        evidence=torch.randn(1,n,384,requires_grad=True)
        p=dict(boxes=boxes,base_logits=logits,logits=logits,selected_local=old,
               memory=torch.randn(1,n,256),coarse_unact=torch.randn(1,n,4),
               selected_boundary_evidence=evidence[:,:300].view(1,300,4,3,32))
        w=load_query_prior('cpu',source='W1')
        selector=LevelSelection.load('level')
        for size in (480,640,800):
            k=(size//8)**2
            total=k+k//4+k//16
            pool=dict(p,ids=torch.arange(n)[None]*total//n)
            ctx=LevelContext(SimpleNamespace(frontend=None),selector,w)
            ctx.raw=evidence
            args=(None,torch.empty(1,total,1),None,torch.empty(1,1,size//8,size//8))
            result=ctx.choose(None,args,dict(pool=pool))
            selected=result['pool']['selected_local']
            ref=pool if size==640 else dict(pool,image_size=size)
            expected=selector(admission_pool(ref,evidence.detach(),w))
            self.assertTrue(torch.equal(selected,expected))
            self.assertEqual(len(selected.unique()),300)
            ev=result['pool']['selected_boundary_evidence']
            g,=torch.autograd.grad(ev.sum(),evidence)
            self.assertEqual(int(g[:,:,0].sum()),300)
            self.assertTrue(torch.all(g[0,selected[0]]==1))
