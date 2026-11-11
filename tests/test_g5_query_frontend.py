"""CPU-only contract checks for the disposable G5 query experiment."""

import unittest

import torch
from torch import nn
from torch.nn import functional as F

from tools.analysis.g5_query_frontend import BoundaryQueryFrontEnd, attach_frontend


def gather(values, indices):
    return values.gather(1, indices[..., None].expand(-1, -1, values.shape[-1]))


class CountingBoxHead(nn.Linear):
    def __init__(self, width):
        super().__init__(width, 4)
        self.seen = []

    def forward(self, values):
        self.seen.append(values.shape[1])
        return super().forward(values)


class FakeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_queries = 300
        self.learn_query_content = False
        self.query_select_method = "default"
        self.eval_spatial_size = None
        self.enc_output = nn.Identity()
        self.enc_score_head = nn.Linear(16, 4)
        self.enc_bbox_head = CountingBoxHead(16)
        self.register_buffer("test_anchors", torch.randn(1, 400, 4))

    def _generate_anchors(self, spatial_shapes, device):
        anchors = self.test_anchors.to(device)
        return anchors, torch.ones_like(anchors[..., :1], dtype=torch.bool)

    def _get_decoder_input(self, memory, shapes, denoising_logits=None, denoising_bbox_unact=None):
        anchors, valid = self._generate_anchors(shapes, memory.device)
        values = self.enc_output(memory * valid)
        logits = self.enc_score_head(values)
        ids = logits.amax(-1).topk(300, dim=1).indices
        selected = gather(values, ids)
        boxes = self.enc_bbox_head(selected) + gather(anchors.expand(memory.shape[0], -1, -1), ids)
        content, references = selected.detach(), boxes.detach()
        if denoising_bbox_unact is not None:
            content = torch.cat((denoising_logits, content), 1)
            references = torch.cat((denoising_bbox_unact, references), 1)
        return content, references, [boxes.sigmoid()] if self.training else [], [gather(logits, ids)] if self.training else []


class FakeEncoder(nn.Module):
    def forward(self, feature):
        return [feature]


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = FakeEncoder()
        self.decoder = FakeDecoder()

    def forward(self, feature, dn_content=None, dn_boxes=None):
        feature = self.encoder(feature)[0]
        return self.decoder._get_decoder_input(feature.flatten(2).transpose(1, 2), [[20, 20]], dn_content, dn_boxes)


class QueryFrontEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(23)
        self.memory = torch.randn(2, 420, 16, requires_grad=True)
        self.logits = torch.randn(2, 420, 4, requires_grad=True)
        self.anchors = torch.randn(2, 420, 4)
        self.feature = torch.randn(2, 16, 20, 20, requires_grad=True)
        self.head = CountingBoxHead(16)
        self.frontend = BoundaryQueryFrontEnd(hidden_dim=16, num_classes=4, pool_size=360, evidence_dim=8)

    def run_frontend(self, **kwargs):
        return self.frontend(self.memory, self.logits, self.anchors, self.feature, self.head, [[20, 20]], **kwargs)

    def test_zero_residual_matches_original_selection_and_queries(self):
        output = self.run_frontend()
        ids = self.logits.amax(-1).topk(300, dim=1).indices
        selected_memory = gather(self.memory, ids)
        expected_boxes = self.head(selected_memory) + gather(self.anchors, ids)
        torch.testing.assert_close(output["content"], selected_memory)
        torch.testing.assert_close(output["boxes_unact"], expected_boxes)
        self.assertEqual(self.head.seen, [360, 300])
        self.assertIs(output, self.frontend.last_output)
        # Top-k ties must retain the archived decoder's exact slot order too.
        self.logits = torch.zeros_like(self.logits)
        output = self.run_frontend()
        ids = self.logits.amax(-1).topk(300, dim=1).indices
        torch.testing.assert_close(output["content"], gather(self.memory, ids))

    def test_pool_supervision_and_selected_encoder_slots_are_distinct(self):
        output = self.run_frontend()
        pool = output["pool"]
        local = pool["selected_local"]
        self.assertEqual(pool["exists_logits"].shape, (2, 360))
        self.assertEqual(output["enc_logits"].shape, (2, 300, 4))
        torch.testing.assert_close(output["enc_logits"], gather(pool["logits"], local))
        torch.testing.assert_close(output["enc_boxes"], gather(pool["boxes"], local))
        self.assertEqual(pool["z"].shape, (2, 360, 8))
        self.assertEqual(pool["relation_logits"].shape, (2, 360, 8))
        pool["exists_logits"].retain_grad()
        F.binary_cross_entropy_with_logits(pool["exists_logits"], torch.ones_like(pool["exists_logits"])).backward()
        selected = torch.zeros_like(pool["exists_logits"], dtype=torch.bool).scatter_(1, local, True)
        self.assertTrue((pool["exists_logits"].grad[~selected] != 0).all())

    def test_residual_gradients_and_detached_negative_control(self):
        output = self.run_frontend()
        output["pool"]["delta_content"].retain_grad()
        output["pool"]["delta_box"].retain_grad()
        (output["content"].square().mean() + output["boxes_unact"].square().mean()).backward()
        for name in ("delta_content", "delta_box"):
            self.assertGreater(output["pool"][name].grad.abs().sum().item(), 0)
        for head in (self.frontend.delta_content_head, self.frontend.delta_box_head):
            self.assertGreater(head[-1].weight.grad.abs().sum().item(), 0)
        self.frontend.zero_grad(set_to_none=True)
        output = self.run_frontend()
        detached_loss = output["content"].detach().square().mean() + output["boxes_unact"].detach().square().mean() + self.memory.sum() * 0
        detached_loss.backward()
        self.assertTrue(all(p.grad is None for p in self.frontend.parameters()))

    def test_force_original_selection_keeps_residuals_trainable(self):
        with torch.no_grad():
            self.frontend.delta_content_head[-1].bias.fill_(0.2)
            self.frontend.delta_box_head[-1].bias.fill_(0.1)
            self.frontend.representative_head[-1].weight.normal_()
        output = self.run_frontend(force_original_selection=True)
        ids = self.logits.amax(-1).topk(300, dim=1).indices
        expected = gather(self.memory, ids)
        torch.testing.assert_close(output["content"], expected + 0.2)
        torch.testing.assert_close(output["boxes_unact"], self.head(expected) + gather(self.anchors, ids) + 0.1)

    def test_neighbors_are_local_and_empty_cells_are_masked(self):
        boxes = torch.tensor([[[0.05, 0.05, 0.01, 0.01], [0.06, 0.06, 0.01, 0.01], [0.9, 0.9, 0.01, 0.01]]])
        indices, valid = self.frontend._local_neighbors(boxes, (640, 640))
        self.assertEqual(indices.shape, (1, 3, 8))
        self.assertEqual(valid.sum(-1).tolist(), [[1, 1, 0]])
        cells = (boxes[..., :2] * 640 // 32).long()
        neighbor_cells = cells[torch.arange(1)[:, None, None], indices]
        self.assertTrue(((neighbor_cells - cells[:, :, None]).abs().amax(-1)[valid] <= 1).all())
        self.assertEqual(indices[0, 0][valid[0, 0]].item(), 1)

    def test_relation_summary_detects_stronger_valid_competitors(self):
        relation_logits = torch.zeros(1, 2, 2)
        valid = torch.tensor([[[True, True], [False, False]]])
        own_quality = torch.tensor([[1.0, 2.0]])
        neighbor_quality = torch.tensor([[[0.0, 0.5], [3.0, 7.0]]])
        before = self.frontend._relation_summary(relation_logits, valid, own_quality, neighbor_quality)
        torch.testing.assert_close(before, torch.tensor([[[0.5, 0.0], [0.0, 0.0]]]))
        neighbor_quality[0, 0, 1] = 3.0
        neighbor_quality[0, 1] = 100.0
        after = self.frontend._relation_summary(relation_logits, valid, own_quality, neighbor_quality)
        # The same p(same-instance)=0.5 now exposes a competitor 2 logits better.
        torch.testing.assert_close(after, torch.tensor([[[0.5, 1.0], [0.0, 0.0]]]))

    def test_attachment_preserves_dn_aux_and_restores_getter(self):
        model = FakeModel().train()
        feature = self.feature
        dn_content = torch.randn(2, 7, 16)
        dn_boxes = torch.randn(2, 7, 4)
        original = model(feature, dn_content, dn_boxes)
        previous = model.decoder._get_decoder_input.__func__
        with attach_frontend(model, self.frontend):
            actual = model(feature, dn_content, dn_boxes)
            for index in (0, 1):
                torch.testing.assert_close(actual[index], original[index])
            for index in (2, 3):
                torch.testing.assert_close(actual[index][0], original[index][0])
                self.assertEqual(actual[index][0].shape[1], 300)
            self.assertEqual(actual[0].shape[1], 307)
            self.assertNotIn(self.frontend, list(model.modules()))
        self.assertIs(model.decoder._get_decoder_input.__func__, previous)
        self.assertFalse(model.encoder._forward_hooks)
        model.eval()
        with attach_frontend(model, self.frontend):
            output = model(feature)
            self.assertEqual(output[2:], ([], []))


if __name__ == "__main__":
    unittest.main()
