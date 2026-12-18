import unittest
from types import SimpleNamespace
import torch
from tools.c_level_selection import LevelSelection, _take
from tools.c_level_query_prior import admission_pool, load_query_prior
from tools.train_c_w1_pair import AdmissionTraining, contrasts

class W1Test(unittest.TestCase):
    def test_training_members_and_source(self):
        torch.manual_seed(7)
        raw = torch.randn(2,1200,384).half()
        pool = dict(logits=torch.randn(2,1200,10).half(), base_logits=torch.randn(2,1200,10).half(),
                    ids=torch.stack([torch.randperm(8400)[:1200] for _ in range(2)]),
                    boxes=torch.rand(2,1200,4).half(), memory=torch.randn(2,1200,256).half(),
                    coarse_unact=torch.randn(2,1200,4).half())
        old = pool['logits'].float().amax(2).topk(300).indices
        pool.update(selected_local=old,selected_boundary_evidence=_take(raw,old).reshape(2,300,4,3,32))
        fp = {k:v.float() if v.is_floating_point() else v for k,v in pool.items()}
        idx = LevelSelection.load('level')(admission_pool(fp,raw.float(),load_query_prior('cpu',source='W1')))
        hook = AdmissionTraining(SimpleNamespace(frontend=None),'cpu')
        hook.capture(None,(raw,))
        out = hook.choose(None,(None,torch.empty(2,8400),None,torch.empty(2,80,80)),dict(pool=pool))
        self.assertEqual(hook.calls,1)
        self.assertGreater(hook.count,0)
        self.assertTrue(torch.equal(idx,out['pool']['selected_local']))
        self.assertTrue(torch.equal(_take(raw,idx),out['pool']['selected_boundary_evidence'].flatten(2)))
        for name,key in [('content','memory'),('boxes_unact','coarse_unact')]:
            self.assertTrue(torch.equal(out[name],_take(pool[key],idx)))
        self.assertIs(pool['logits'],out['pool']['logits'])
        self.assertIs(pool['selected_local'],old)

    def test_deltas_in_points(self):
        delta = contrasts({'NN':[.30],'NS':[.302],'SN':[.301],'SS':[.303]},[.304])
        for key,expected in [('adaptation',.1),('inference',.2),('net',.3),('vs_frozen',-.1)]:
            self.assertAlmostEqual(delta[key][0],expected)
