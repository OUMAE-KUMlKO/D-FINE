import copy
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from src.zoo.dfine.boundary_sampling import BoundaryFirstSamplingHead
from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd
from src.zoo.dfine.dfine_decoder import DFINETransformer
from tools.query_ablation_no_g5 import NativeQueryFrontEnd, configure_query_ablation


class Features(nn.Module):
    def forward(self, images):
        features = F.avg_pool2d(images, 8).expand(-1, 256, -1, -1)
        return [features, F.avg_pool2d(features, 2), F.avg_pool2d(features, 4)]


def source_model():
    model = nn.Module()
    model.backbone = Features()
    model.encoder = nn.Identity()
    model.decoder = DFINETransformer(num_classes=3, feat_channels=[256]*3, num_points=[3, 6, 3],
                                     dim_feedforward=128, num_denoising=2)
    model.frontend = BoundaryScoreFrontEnd(num_classes=3, export_boundary_evidence=True)
    model.first_sampling_head = BoundaryFirstSamplingHead()
    model.first_sampling_enabled = True
    model.refiner = nn.Linear(16, 16)
    return model


class QueryAblationTests(unittest.TestCase):
    def test_native_topk_ties_detach_and_evidence(self):
        source = source_model()
        front = NativeQueryFrontEnd(source.frontend)
        memory = torch.randn(2, 450, 256, requires_grad=True)
        logits = torch.ones(2, 450, 3, requires_grad=True)
        anchors = torch.randn(2, 450, 4)
        feature = torch.rand(2, 256, 15, 30)
        head = nn.Linear(256, 4)
        out = front(memory, logits, anchors, feature, head, None, [(15, 30)])
        selected, scores, selected_anchors = source.decoder._select_topk(memory, logits, anchors, 300)
        boxes = head(selected) + selected_anchors
        for key, value in dict(content=selected, boxes_unact=boxes, enc_boxes=boxes.sigmoid(),
                               enc_logits=scores).items():
            self.assertTrue(torch.equal(out[key], value))
        self.assertFalse(out['content'].requires_grad)
        self.assertFalse(out['boxes_unact'].requires_grad)
        self.assertTrue(out['enc_boxes'].requires_grad and out['enc_logits'].requires_grad)
        expected = source.frontend._structured_boundary_evidence(feature, boxes.detach().sigmoid(), (120, 240))
        torch.testing.assert_close(out['pool']['selected_boundary_evidence'], expected)

    def test_both_live_detectors(self):
        for variant in ('cq', 'q'):
            with self.subTest(variant=variant):
                source = source_model()
                model = configure_query_ablation(source, variant)
                head = model.boundary_content.head
                self.assertEqual(len(head.state_dict()), 12)
                self.assertEqual(sum(p.numel() for p in head.parameters()), 75936)
                self.assertFalse(hasattr(model, 'refiner'))
                if variant == 'cq':
                    self.assertIs(model.frontend, source.frontend)
                else:
                    self.assertEqual(list(model.frontend.state_dict()), ['projection.weight', 'projection.bias'])
                clone = copy.deepcopy(model)
                self.assertIs(clone.decoder.decoder.layers[0].cross_attn.ms_deformable_attn_core.__self__,
                              clone.boundary_content)
                images = torch.rand(1, 1, 128, 128)
                targets = [dict(labels=torch.tensor([1]), boxes=torch.tensor([[.5, .5, .2, .2]]))]
                out = model(images, targets)
                count = 336 if variant == 'cq' else 300
                self.assertEqual(out['enc_aux_outputs'][0]['pred_logits'].shape[1], count)
                self.assertEqual('selected_indices' in out['enc_meta'], variant == 'cq')
                self.assertGreater(model.boundary_content.last_stats['dn_queries'], 0)
                self.assertTrue(model.boundary_content.last_stats['dn_exact'])
                self.assertEqual(float(model.boundary_content.last_stats['ordinary_relative_change']), 0.)
                out['pred_logits'].square().mean().backward()
                self.assertGreater(float(model.first_sampling_head.projection.weight.grad.abs().sum()), 0.)
                self.assertGreater(float(head.content_out[0].weight.grad.abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main()
