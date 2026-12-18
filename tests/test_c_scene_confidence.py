import unittest
import torch
from tools.c_scene_confidence import describe, recalibrate, scene_confidence

class SceneTest(unittest.TestCase):
    def test_bands_and_permutation(self):
        idx=torch.arange(1200)
        x=torch.linspace(3,-4,1200)[None,:,None].expand(2,-1,3)
        p=dict(base_logits=x,logits=x+.25,boxes=torch.ones(2,1200,4)/64,
               ids=idx[None].expand(2,-1),selected_local=idx[:300][None].expand(2,-1),
               selected_boundary_evidence=torch.randn(2,300,4,3,32))
        a=describe(p)
        self.assertEqual(a.shape,(2,10))
        self.assertTrue(torch.allclose(a[:,5:8],torch.full((2,3),.25)))
        perm=torch.randperm(1200)
        for k in ('ids','boxes','base_logits','logits'):
            p[k]=p[k][:,perm]
        p['selected_local']=perm.argsort()[p['selected_local']]
        self.assertTrue(torch.allclose(a,describe(p)))
        p['logits']=p['logits']+2
        self.assertTrue(torch.equal(a[:,:5],describe(p)[:,:5]))

    def test_order_is_invariant(self):
        p=torch.rand(300).sort(descending=True).values
        records=[dict(scores=p,boxes=torch.rand(300,4),labels=torch.arange(300)) for _ in range(2)]
        new=recalibrate(records,torch.tensor([.3,-.2]))
        for row,out,d in zip(records,new,[.3,-.2]):
            self.assertIs(row['boxes'],out['boxes'])
            self.assertIs(row['labels'],out['labels'])
            self.assertTrue((out['scores'][:-1]>=out['scores'][1:]).all())
            self.assertTrue(torch.allclose((p.logit()+d).sigmoid(),out['scores'],atol=2e-7))

    def test_saved_rule_and_teardown(self):
        from types import SimpleNamespace
        import json
        from pathlib import Path
        front = torch.nn.Identity()
        model = SimpleNamespace(frontend=front)
        post = torch.nn.Identity()
        p = dict(base_logits=torch.ones(1,1200,2), logits=torch.zeros(1,1200,2),
                 ids=torch.arange(1200)[None], boxes=torch.rand(1,1200,4),
                 selected_boundary_evidence=torch.randn(1,300,4,3,32))
        rows = [dict(scores=torch.tensor([.7,.3]))]
        cfg = Path(__file__).resolve().parents[1]/'configs/query_research/c_scene_confidence_25135.json'
        for name,rule in json.loads(cfg.read_text()).items():
            with scene_confidence(model, post, name):
                self.assertIs(front(dict(pool=p))['pool'], p)
                w = torch.tensor(rule['weight'])
                d = (describe(p)[:,:len(w)]-torch.tensor(rule['mu'])) @ w
                self.assertTrue(torch.equal(post(rows)[0]['scores'],recalibrate(rows,d)[0]['scores']))
            self.assertIs(post(rows),rows)

    def test_stage_two_live_q_evidence(self):
        from types import SimpleNamespace
        from tools.train_c_level_stage2 import LevelContext
        from tools.c_level_query_prior import admission_pool, load_query_prior
        from tools.c_level_selection import LevelSelection, _take
        torch.manual_seed(4)
        evidence = torch.randn(1,1200,384,requires_grad=True)
        pool = dict(base_logits=torch.randn(1,1200,10), logits=torch.randn(1,1200,10),
                    ids=torch.randperm(8400)[:1200][None], boxes=torch.rand(1,1200,4),
                    memory=torch.randn(1,1200,256), coarse_unact=torch.randn(1,1200,4))
        old = pool['logits'].amax(2).topk(300).indices
        pool.update(selected_local=old,selected_boundary_evidence=_take(evidence,old).reshape(1,300,4,3,32))
        weight = load_query_prior('cpu',source='W1')
        level = LevelSelection.load('level')
        ref = level(admission_pool(pool,evidence.detach(),weight))
        hook = LevelContext(SimpleNamespace(frontend=None),level,admission_weight=weight)
        hook.capture(None,(evidence,))
        updated = hook.choose(None,(None,torch.empty(1,8400),None,torch.empty(1,80,80)),dict(pool=pool))
        self.assertTrue(torch.equal(ref,updated['pool']['selected_local']))
        self.assertEqual(ref.unique().numel(),300)
        self.assertTrue(torch.equal(updated['content'],_take(pool['memory'],ref)))
        self.assertTrue(torch.equal(updated['boxes_unact'],_take(pool['coarse_unact'],ref)))
        updated['pool']['selected_boundary_evidence'].sum().backward()
        self.assertTrue(torch.equal(evidence.grad[:,:,0],torch.zeros(1,1200).scatter_(1,ref,1.)))
