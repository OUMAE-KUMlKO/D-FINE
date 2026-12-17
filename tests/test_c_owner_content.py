import unittest
import torch
from tools.train_c_owner_content import ContentHead, owner_inputs


class ContentTest(unittest.TestCase):
    def test_pair_and_zero(self):
        boxes = torch.tensor(
            [
                [
                    [0.3, 0.3, 0.1, 0.1],
                    [0.31, 0.3, 0.1, 0.1],
                    [0.32, 0.3, 0.1, 0.1],
                    [0.7, 0.7, 0.1, 0.1],
                    [0.65, 0.3, 0.1, 0.1],
                    [0.45, 0.6, 0.1, 0.1],
                ]
            ]
        )
        l = torch.tensor([[[4.0, 0.0], [3.0, 1.0], [2.0, 1.0], [1.0, 2.0], [1.0, 0.0], [0.3, 0.1]]])
        old = torch.arange(4)[None]
        pool = dict(boxes=boxes, logits=l, base_logits=l, memory=torch.randn(1, 6, 256), selected_local=old)
        new = torch.tensor([[0, 4, 5, 3]])
        evidence = torch.randn(1, 6, 384)
        own, source, mask = owner_inputs(pool, evidence, new)
        self.assertEqual(mask.tolist(), [[True, False, False, False]])
        self.assertTrue(torch.equal(source[0, 0, :256], pool['memory'][0, 1]))
        self.assertTrue(torch.equal(own[0, 0, 256:], evidence[0, 0]))
        head = ContentHead()
        self.assertEqual(sum(p.numel() for p in head.parameters()), 28960)
        y = head(source, mask)
        self.assertEqual(int(y.count_nonzero()), 0)
        y.sum().backward()
        self.assertTrue(head[-1].weight.grad.abs().sum() > 0)
        with torch.no_grad():
            head[-1].bias.fill_(1.0)
        self.assertEqual(int(head(own, mask).count_nonzero()), 256)
        self.assertFalse(owner_inputs(pool, evidence, old)[2].any())


if __name__ == '__main__':
    unittest.main()
