import unittest
from types import SimpleNamespace

import torch
from torch import nn

from tools.c_peer_prior import PeerPrior, PeerContext, peer_features


class PeerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.logits = torch.tensor([[[0., -2.], [-1., 3.], [0., 0.]]], requires_grad=True)
        self.boxes = torch.tensor([[[.1,.1,.2,.2], [.8,.8,.1,.1], [.1,.1,.2,.2]]], requires_grad=True)
        self.ids = torch.tensor([[2,1,0]])
        self.pool = dict(selected_local=self.ids, boxes=self.boxes, base_logits=self.logits,
                         logits=self.logits.flip(1))

    def test_selected_key_direction_and_overlap(self):
        features = peer_features(self.pool, 'native')
        self.assertEqual(features.shape, (1,3,3,4))
        self.assertFalse(features.requires_grad)
        self.assertEqual(features[0,0,:,0].argmax().item(), 1)
        self.assertTrue(torch.equal(features[0,0,:,0], features[0,2,:,0]))
        self.assertEqual(features[0,0,1,3].item(), 0.)
        self.assertAlmostEqual(features[0,0,2,3].item(), features[0,0,2,1].item(), places=5)
        self.assertFalse(torch.equal(features, peer_features(self.pool, 'boundary')))
        self.pool['logits'] = self.logits
        self.assertTrue(torch.equal(features, peer_features(self.pool, 'boundary')))

    def test_first_attention_and_off(self):
        attn = nn.MultiheadAttention(8, 2, batch_first=True).requires_grad_(False)
        front = nn.Identity()
        obj = SimpleNamespace(frontend=front, decoder=SimpleNamespace(
            decoder=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)])))
        head = PeerPrior(2)
        x = torch.randn(1,3,8)
        q = x + 1
        def forward():
            front(dict(pool=self.pool))
            return attn(q, q, value=x, attn_mask=None)[0]
        orig = forward()
        with PeerContext(obj, head, 'boundary') as ctx:
            initial = forward()
            self.assertTrue(torch.equal(orig, initial))
            initial.square().sum().backward()
            self.assertGreater(head.weight.grad.norm().item(), 0.)
            self.assertIsNone(self.logits.grad)
            with torch.no_grad():
                head.weight[0,0] = 1
            self.assertFalse(torch.equal(orig, forward()))
            self.assertEqual(ctx.used, 1)
            ctx.enabled = False
            self.assertTrue(torch.equal(orig, forward()))
        self.assertTrue(torch.equal(orig, forward()))

    def test_batch_head_order_and_ties(self):
        self.pool['base_logits'] = torch.zeros_like(self.logits)
        f = peer_features(self.pool, 'native')
        self.assertTrue(torch.isfinite(f).all())
        head = PeerPrior(2)
        with torch.no_grad():
            head.weight.copy_(torch.eye(2,4))
        batch = torch.cat([f, 2*f])
        out = head(batch)
        self.assertEqual(out.shape, (4,3,3))
        for i in range(4):
            self.assertTrue(torch.equal(out[i], batch[i//2,:,:,i%2]))


if __name__ == '__main__':
    unittest.main()
