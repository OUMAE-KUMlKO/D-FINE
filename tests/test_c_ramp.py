import unittest
import torch
from tools.train_c_schedule_batch import exposure, choose_indices, ARMS

class TestRamp(unittest.TestCase):
    def test_controlled_exposure(self):
        for a,total in zip(ARMS,[0,6464,3232,3232]):
            count=[sum(sum(exposure(a,b,r)) for r in range(8)) for b in range(404)]
            self.assertEqual(sum(count),total)
            if a=='ramp':
                self.assertEqual((count[0],count[-1]),(0,16))
                self.assertEqual(count,sorted(count))
            if a=='mixed':self.assertEqual(set(count),{8})
    def test_one_set_per_image(self):
        native=torch.arange(300).repeat(2,1)
        fixed=native+1
        actual=choose_indices(native,fixed,[True,False])
        self.assertTrue(torch.equal(actual[0],fixed[0]))
        self.assertTrue(torch.equal(actual[1],native[1]))
        self.assertEqual(actual.shape,(2,300))
