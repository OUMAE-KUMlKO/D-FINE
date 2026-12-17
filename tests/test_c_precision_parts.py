import unittest

import torch

from tools.evaluate_c_precision_parts import combine


class PartsTest(unittest.TestCase):
    def test_independent_transfers_keep_selection_and_sources(self):
        def sample(x):
            z = torch.tensor([[x]])
            return dict(content=z+1,boxes_unact=z+2,pool=dict(selected_local=z,selected_boundary_evidence=z+3))
        original, challenger = sample(0), sample(10)
        for mode, wanted in [('reference',(1,12,3)), ('spatial',(1,12,13)), ('memory',(11,2,3))]:
            actual = combine(original, challenger, mode)
            self.assertEqual((actual['content'].item(),actual['boxes_unact'].item(),
                             actual['pool']['selected_boundary_evidence'].item()), wanted)
            self.assertIs(actual['pool']['selected_local'],original['pool']['selected_local'])
        self.assertEqual(original['pool']['selected_boundary_evidence'].item(),3)
        self.assertEqual(challenger['pool']['selected_boundary_evidence'].item(),13)


if __name__ == '__main__':
    unittest.main()
