"""The second sampler must see the updated query/reference, not only the C coarse box."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

from src.zoo.dfine.boundary_score import DFINEBoundaryScore
from src.zoo.dfine.dfine_decoder import DFINETransformer
from tests.test_boundary_first_sampling import Pyramid


class StateSecondSamplingTests(unittest.TestCase):
    def make_model(self):
        torch.manual_seed(32)
        decoder = DFINETransformer(num_classes=4, hidden_dim=16, num_queries=300,
            feat_channels=[16]*3, feat_strides=[8,16,32], num_levels=3, num_layers=6,
            nhead=8, num_points=[3,6,3], dim_feedforward=32, num_denoising=4)
        model = DFINEBoundaryScore(nn.Identity(), Pyramid(), decoder, hidden_dim=8,
            query_pool_size=360, query_evidence_dim=32, checkpoint_strips=False,
            first_sampling=True, second_sampling=True, second_sampling_stateful=True)
        with torch.no_grad():
            model.first_sampling_head.projection.weight.normal_(std=.01)
            model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in model.decoder.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
        return model

    def test_zero_output_and_inputs_are_used_after_output_projection_updates(self):
        from src.zoo.dfine.boundary_sampling import BoundaryStateSamplingHead
        head = BoundaryStateSamplingHead()
        self.assertEqual(sum(p.numel() for p in head.parameters()), 44608)
        e, q = torch.randn(1,3,4,3,32), torch.randn(1,3,256)
        b = torch.tensor([[[.4,.5,.2,.1]]]).expand(1,3,4).clone()
        torch.testing.assert_close(head(e,q,b,b), torch.zeros(1,3,8,3,2), rtol=0, atol=0)
        with torch.no_grad():
            head.projection.weight.normal_(std=.01)
        original = head(e,q,b,b)
        self.assertGreater((original-head(e,q.flip(-1),b,b)).abs().sum(), 0)
        shifted = b.clone(); shifted[...,0] += .03
        self.assertGreater((original-head(e,q,shifted,b)).abs().sum(), 0)
        self.assertLessEqual(original.abs().max(), 2.)

    def test_zero_head_identity_cached_sampling_and_current_state(self):
        model = self.make_model().eval()
        images = torch.randn(1,16,160,192)
        records, incoming = [], []
        model.second_sampling_observer = lambda event,payload: records.append((event,payload))
        handle = model.decoder.decoder.layers[1].register_forward_pre_hook(
            lambda module,args: incoming.append((args[0].detach().clone(),args[1].detach().clone())))
        with torch.no_grad(), patch.object(model.frontend, '_structured_boundary_evidence',
                wraps=model.frontend._structured_boundary_evidence) as sampling:
            on = model(images)
            self.assertEqual(sampling.call_count,1)
            model.second_sampling_enabled=False
            off=model(images)
        handle.remove()
        torch.testing.assert_close(on['pred_boxes'],off['pred_boxes'],rtol=0,atol=0)
        torch.testing.assert_close(on['pred_logits'],off['pred_logits'],rtol=0,atol=0)
        state = next(p for e,p in records if e=='sampling_input')
        torch.testing.assert_close(state['current_query'],incoming[0][0],rtol=0,atol=0)
        torch.testing.assert_close(state['current_boxes'],incoming[0][1].squeeze(2),rtol=0,atol=0)
        first = next(p['boxes'] for e,p in records if e=='layer_boxes' and p['layer_index']==0)
        torch.testing.assert_close(state['current_boxes'],first,rtol=0,atol=0)
        self.assertGreater((state['current_boxes']-state['coarse_boxes']).abs().sum(),0)

    def test_gradient_dn_and_later_layers(self):
        model=self.make_model().train()
        for name,p in model.named_parameters():
            p.requires_grad_(name.startswith('second_sampling_head.'))
        images=torch.randn(1,16,160,192)
        targets=[{'labels':torch.tensor([0,1]),'boxes':torch.tensor([[.3,.4,.1,.15],[.6,.7,.08,.1]])}]
        events=[]
        model.second_sampling_observer=lambda e,p:events.append((e,p))
        out=model(images,targets)
        loss=(out['pred_boxes']-.4).abs().sum()
        loss.backward()
        self.assertGreater(model.second_sampling_head.projection.weight.grad.abs().sum(),0)
        self.assertEqual(model.second_sampling_head.input_projection.weight.grad.abs().sum(),0)
        with torch.no_grad():
            model.second_sampling_head.projection.weight.add_(-.01*model.second_sampling_head.projection.weight.grad)
        model.zero_grad(set_to_none=True);events.clear()
        out=model(images,targets)
        (out['pred_boxes']-.4).abs().sum().backward()
        self.assertGreater(model.second_sampling_head.input_projection.weight.grad.abs().sum(),0)
        attn=next(p for e,p in events if e=='second_attention')
        n=out['dn_meta']['dn_num_split'][0]
        self.assertGreater(n,0)
        torch.testing.assert_close(attn['locations'][:,:n],attn['original_locations'][:,:n],rtol=0,atol=0)
        torch.testing.assert_close(attn['locations'][...,3:,:],attn['original_locations'][...,3:,:],rtol=0,atol=0)
        state=next(p for e,p in events if e=='sampling_input')
        self.assertEqual(state['current_query'].shape[1],300)
        self.assertFalse(state['current_query'].requires_grad)
        self.assertFalse(state['current_boxes'].requires_grad)


if __name__=='__main__':
    unittest.main()
