import unittest
import torch
from tools.final_only_sampling_gradient import FinalOnlySamplingGradient


class GradientRoutingTests(unittest.TestCase):
    def test_only_sampler_leaf_gradient_changes_with_shared_upstream(self):
        for scale in (1., 256.):
            torch.manual_seed(9)
            encoder = torch.nn.Parameter(torch.randn(3, 4))
            sampler = torch.nn.Parameter(torch.randn(4, 4))
            decoder = torch.nn.Parameter(torch.randn(4, 2))
            params = (encoder, sampler, decoder)
            query = encoder @ sampler
            boxes = query @ decoder
            losses = dict(loss_bbox=boxes.abs().mean(), loss_giou=boxes.square().mean(),
                          loss_vfl=query.sin().sum(), loss_bbox_aux_0=encoder.square().sum())
            full = sum(losses.values()) * scale
            expected = torch.autograd.grad(full, params, retain_graph=True)
            loc = torch.autograd.grad((losses['loss_bbox']+losses['loss_giou'])*scale,
                                      sampler, retain_graph=True)[0]
            with FinalOnlySamplingGradient(sampler) as route:
                route.prepare(losses, scale)
                full.backward()
                self.assertEqual(route.replacements, 1)
            for actual, wanted in ((encoder.grad,expected[0]),(sampler.grad,loc),(decoder.grad,expected[2])):
                torch.testing.assert_close(actual,wanted)
            self.assertFalse(torch.allclose(sampler.grad,expected[1]))

    def test_zero_localization_gradient_does_not_admit_auxiliary_gradient(self):
        weight=torch.nn.Parameter(torch.ones(2))
        losses=dict(loss_bbox=(weight*0).sum(),loss_giou=(weight*0).sum(),loss_vfl=weight.sum())
        with FinalOnlySamplingGradient(weight) as route:
            route.prepare(losses,256.)
            (sum(losses.values())*256.).backward()
        torch.testing.assert_close(weight.grad,torch.zeros_like(weight))


if __name__=='__main__':
    unittest.main()
