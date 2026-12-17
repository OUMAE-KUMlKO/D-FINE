import unittest

import torch
from torch import nn

from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd


class RerankingStrengthTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.front = BoundaryScoreFrontEnd(hidden_dim=16, num_classes=3, pool_size=400,
            evidence_dim=4, export_boundary_evidence=True).eval()
        nn.init.normal_(self.front.delta_projection.weight, std=.2)
        self.memory = torch.randn(1, 400, 16)
        self.logits = torch.randn(1, 400, 3)
        self.args = (self.memory, self.logits, torch.randn(1, 400, 4),
                     torch.randn(1, 16, 20, 20), nn.Linear(16, 4), nn.Linear(16, 3), [(20, 20)])

    @torch.no_grad()
    def test_identity_and_zero_keep_gather_aligned(self):
        from tools.c_reranking_strength import CScoreStrength
        base = self.front(*self.args)
        with CScoreStrength(self.front, 1):
            one = self.front(*self.args)
        for key in ('content', 'boxes_unact', 'enc_logits', 'enc_boxes'):
            self.assertTrue(torch.equal(base[key], one[key]))
        with CScoreStrength(self.front, 0):
            zero = self.front(*self.args)
        pool = zero['pool']
        ids = pool['selected_local']
        expected = pool['base_logits'].amax(-1).argsort(descending=True, stable=True)[:, :300]
        self.assertTrue(torch.equal(ids, expected))
        self.assertTrue(torch.equal(zero['content'], pool['memory'].gather(1, ids[..., None].expand(-1,-1,16))))
        self.assertTrue(torch.equal(zero['boxes_unact'], pool['coarse_unact'].gather(1, ids[...,None].expand(-1,-1,4))))
        all_evidence = self.front._structured_boundary_evidence(self.args[3], pool['boxes'], (160,160), pool['memory'])
        self.assertTrue(torch.equal(pool['selected_boundary_evidence'], all_evidence[:, ids[0]]))
        self.assertTrue(torch.equal(base['enc_logits'], self.front(*self.args)['enc_logits']))

    def test_hook_removed_on_exception(self):
        from tools.c_reranking_strength import CScoreStrength
        before = len(self.front.delta_projection._forward_hooks)
        with self.assertRaisesRegex(RuntimeError, 'stop'):
            with CScoreStrength(self.front, .5):
                raise RuntimeError('stop')
        self.assertEqual(len(self.front.delta_projection._forward_hooks), before)


if __name__ == '__main__':
    unittest.main()
