import unittest
import torch
from tools.evaluate_c_group_backup import protect, group_plans


class BackupTest(unittest.TestCase):
    def test_protect_first_even_if_retained(self):
        old=torch.arange(7)
        # Candidate 1 is safe. Keep 4 as the first backup to leader 3.
        # Drop 2, 5, 6, whereas the rank control protects 2 and drops 4.
        coarse=torch.tensor([0,1,7,3,8,9,10])
        boss=torch.tensor([-1,0,0,-1,3,3,0])
        out=protect(old,coarse,boss)
        self.assertEqual(out['backup'].tolist(),[0,1,7,3,4,8,9])
        self.assertEqual(out['rank'].tolist(),[0,1,2,3,7,8,9])

    def test_no_changes(self):
        old=torch.arange(3)
        for new in (old,torch.tensor([0,3,2])):
            result=protect(old,new,torch.tensor([-1,0,-1]))
            self.assertTrue(torch.equal(result["coarse"],new))
            self.assertTrue(all(torch.equal(result[k],old) for k in ("rank","backup")))

    def test_coarse_equivalence(self):
        from tools.evaluate_c_redundant_slots import allocate
        gen=torch.Generator().manual_seed(0)
        b=torch.rand((80,4),generator=gen)*.15+.3
        l=torch.rand((80,2),generator=gen)*3
        old=l.amax(1).argsort(descending=True)[:30]
        got=group_plans(b,l,l,old)
        c=allocate(b,b,l,l,old)['coarse']
        self.assertTrue(torch.equal(got['coarse'],c))
        self.assertTrue((got['backup']!=old).any())
        a,r=got['backup'],got['rank']
        self.assertTrue(torch.equal(a[a!=old],r[r!=old]))


if __name__=='__main__':
    unittest.main()
