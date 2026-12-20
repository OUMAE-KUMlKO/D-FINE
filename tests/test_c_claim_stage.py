from types import SimpleNamespace
import torch
import unittest
from unittest.mock import patch
from contextlib import nullcontext
from tools import train_c_level_stage2 as stage
from tools.c_claim_rank import claim_delta,load_claim_rank

class Detector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p=torch.nn.Parameter(torch.zeros(()))
    def forward(self,x):
        return dict(pred_logits=x,pred_boxes=torch.ones(1,2,4)*.3)

class TestMatched(unittest.TestCase):
    def test_order_and_observers(self):
        a,b=Detector().eval(),Detector().eval()
        x=torch.tensor([[[.2,-.1],[-1.,.6]]])
        def rank(model,weight):
            return model.register_forward_hook(lambda m,args,out:dict(out,pred_logits=out['pred_logits']+.3))
        solver=SimpleNamespace(model=a,ema=SimpleNamespace(module=b),last_epoch=72,
            evaluate_components=lambda epoch:dict(raw=a(x),ema=b(x)))
        with patch.object(stage,'LevelContext',return_value=nullcontext()),patch.object(stage,'query_prior',rank):
            old=stage.with_prior(solver,None,None)
            new=stage.with_prior(solver,None,None,extra_rank=True)
        for k in ('raw','ema'):
            self.assertTrue(torch.equal(old[k]['pred_logits'],x+.3))
            expected=x+.3+claim_delta(old[k]['pred_boxes'],x+.3,load_claim_rank('cpu'))
            self.assertTrue(torch.equal(new[k]['pred_logits'],expected))
        for m in (a,b):
            self.assertFalse(m._forward_hooks)
            self.assertTrue(torch.equal(m(x)['pred_logits'],x))
