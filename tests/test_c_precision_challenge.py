import unittest

import torch

from tools.c_precision_challenge import challenge


class TestPrecisionChallenge(unittest.TestCase):
    def fixture(self):
        gt = torch.tensor([[.5,.5,.2,.2]])
        coarse = torch.tensor([[.5,.5,.14,.2], [.8,.8,.1,.1], [.5,.5,.2,.2]])
        final = torch.tensor([[.5,.5,.12,.2], [.8,.8,.1,.1]])
        return dict(boxes=coarse, logits=torch.tensor([[3.,0.],[0.,-1.],[-2.,0.]]),
                    selected=torch.tensor([0,1]), matched=torch.tensor([0]), predictions=final,
                    top=torch.tensor([0,2]), gt=gt, labels=torch.tensor([0]), small=torch.tensor([True]))

    def test_identical_incoming_candidate_despite_wrong_c_class(self):
        args = self.fixture()
        plan, counts = challenge(**args)
        self.assertEqual(plan, [[0,2,0,1]])
        self.assertEqual(counts['eligible'], 1)
        self.assertEqual(counts['outside75'], 1)
        self.assertEqual(counts['incoming_class_correct'], 0)

    def test_no_strict_advantage_or_no_spare(self):
        args = self.fixture()
        args['boxes'][2] = args['boxes'][0]
        self.assertEqual(challenge(**args)[0], [])
        args = self.fixture()
        args['matched'] = torch.tensor([0,1])
        self.assertEqual(challenge(**args)[0], [])

    def test_excludes_missed_and_precise(self):
        args = self.fixture()
        for width in (.05,.2):
            args['predictions'][0,2] = width
            self.assertEqual(challenge(**args)[0], [])


if __name__ == '__main__':
    unittest.main()
