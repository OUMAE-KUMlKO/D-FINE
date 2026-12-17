import unittest
import torch
from tools.evaluate_c_redundant_slots import plans


class SlotsTest(unittest.TestCase):
    def sample(self):
        boxes=torch.tensor([[.1,.2,.1,.1],[.11,.2,.1,.1],[.5,.5,.1,.1],
                            [.49,.5,.1,.1],[.7,.6,.1,.1]])
        logits=torch.tensor([[4.,1.],[3.,1.],[1.,2.],[1.,1.5],[.7,1.]])
        return boxes, logits

    def test_matching_and_controls(self):
        b,l=self.sample()
        p=plans(b,b,l,l,torch.arange(3))
        self.assertEqual(p['duplicate_novel'].tolist(),[0,4,2])
        self.assertEqual(p['tail_novel'].tolist(),[0,1,4])
        self.assertEqual(p['tail_next'].tolist(),[0,1,3])
        self.assertEqual(p['duplicate_next'].tolist(),[0,3,2])

    def test_protection(self):
        b,l=self.sample()
        moved=b.clone()
        moved[1,0]=.3
        native=l.clone()
        native[1,0]=5
        other=l.clone()
        other[1]=other[1].flip(0)
        for x,y,z in [(moved,l,l),(b,native,l),(b,l,other)]:
            p=plans(b,x,y,z,torch.arange(3))
            self.assertTrue(all(torch.equal(t,torch.arange(3)) for t in p.values()))

    def test_chain(self):
        b,l=self.sample()
        b[1,0]=.13
        b[2,0]=.16
        b[2,1]=.2
        l[2]=l[2].flip(0)
        p=plans(b,b,l,l,torch.arange(3))
        self.assertEqual(p['duplicate_novel'].tolist(),[0,3,2])



class CoverageTest(unittest.TestCase):
    def test_qualified_overlap_and_tail(self):
        from tools.evaluate_c_redundant_slots import allocate
        b,l=SlotsTest().sample()
        out=allocate(b,b,l,l,torch.arange(3))
        self.assertEqual(out['dual'].tolist(),[0,4,2])
        self.assertEqual(out['tail'].tolist(),[0,1,4])
        self.assertTrue(torch.equal(out['dual'],out['coarse']))
        moved=b.clone()
        moved[1,0]=.3
        out=allocate(b,moved,l,l,torch.arange(3))
        self.assertEqual(out['dual'].tolist(),[0,1,2])
        self.assertEqual(out['coarse'].tolist(),[0,4,2])
        self.assertTrue(torch.equal(out['dual'],out['tail']))

    def test_high_scoring_backup_can_survive(self):
        from tools.evaluate_c_redundant_slots import allocate
        b,l=SlotsTest().sample()
        l[3:]=-10
        out=allocate(b,b,l,l,torch.arange(3))
        self.assertTrue(all(torch.equal(v,torch.arange(3)) for v in out.values()))


if __name__=='__main__':
    unittest.main()
