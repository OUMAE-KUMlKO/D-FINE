"""Focused CPU contracts for the trainable G5 query initializer."""

import copy
import unittest

import torch
from torch import nn

from src.zoo.dfine.boundary_query_frontend import BoundaryQueryFrontEnd
from src.zoo.dfine.boundary_query import DFINEBoundaryQuery
from src.zoo.dfine.boundary_query_criterion import BoundaryQueryCriterion
from src.zoo.dfine.all_layer_strip import DFINEAllLayerStrip
from src.zoo.dfine.dfine_decoder import DFINETransformer


def gather(values, indices):
    return values.gather(1, indices[..., None].expand(-1, -1, values.shape[-1]))


class FeatureEncoder(nn.Module):
    hidden_dim = 16

    def forward(self, feature):
        return [feature]


def tiny_decoder(num_denoising=0):
    return DFINETransformer(
        num_classes=4, hidden_dim=16, num_queries=300, feat_channels=[16],
        feat_strides=[8], num_levels=1, num_layers=6, nhead=4,
        dim_feedforward=32, num_denoising=num_denoising,
    )


class BoundaryQueryModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(42)
        self.frontend = BoundaryQueryFrontEnd(hidden_dim=16, num_classes=4, pool_size=360, evidence_dim=8)
        self.memory = torch.randn(1, 400, 16, requires_grad=True)
        self.logits = torch.randn(1, 400, 4, requires_grad=True)
        self.anchors = torch.randn(1, 400, 4)
        self.feature = torch.randn(1, 16, 20, 20, requires_grad=True)
        self.bbox_head = nn.Linear(16, 4)

    def run_frontend(self):
        return self.frontend(self.memory, self.logits, self.anchors, self.feature, self.bbox_head, [[20, 20]])

    def test_zero_identity_selected_only_construction_and_no_saved_graph(self):
        counts = []
        handles = [head.register_forward_pre_hook(lambda _m, args: counts.append(args[0].shape[1]))
                   for head in (self.frontend.delta_content_head, self.frontend.delta_box_head)]
        output = self.run_frontend()
        for handle in handles:
            handle.remove()
        ids = self.logits.amax(-1).topk(300, dim=1).indices
        memory = gather(self.memory, ids)
        torch.testing.assert_close(output['content'], memory)
        torch.testing.assert_close(output['boxes_unact'], self.bbox_head(memory) + gather(self.anchors, ids))
        self.assertEqual(counts, [300, 300])
        self.assertEqual(output['pool']['boxes'].shape, (1, 360, 4))
        self.assertEqual(output['pool']['delta_content'].shape, (1, 300, 16))
        self.assertEqual(output['enc_logits'].shape, (1, 300, 4))
        self.assertFalse(hasattr(self.frontend, 'last_output'))
        copy.deepcopy(self.frontend)  # EMA must remain safe after a grad-enabled forward.
        self.logits = torch.zeros_like(self.logits)
        tied = self.run_frontend()
        torch.testing.assert_close(tied['content'], gather(self.memory, self.logits.amax(-1).topk(300, dim=1).indices))

    def test_existence_is_aux_only_representative_weight_and_box_bound(self):
        before = self.run_frontend()
        with torch.no_grad():
            self.frontend.exists_head[-1].bias.fill_(50)
            self.frontend.representative_head[-1].bias.fill_(2)
            self.frontend.delta_box_head[-1].bias.fill_(2)
            self.frontend.delta_content_head[-1].bias.fill_(0.2)
        after = self.run_frontend()
        torch.testing.assert_close(after['pool']['score'], before['pool']['score'] + 1)
        torch.testing.assert_close(after['content'], before['content'] + 0.2)
        torch.testing.assert_close(after['boxes_unact'], before['boxes_unact'] + 0.5 * torch.tensor(2.).tanh())
        torch.testing.assert_close(after['enc_boxes'], before['enc_boxes'])

    def test_selection_only_changes_candidates_without_content_or_reference_changes(self):
        self.frontend = BoundaryQueryFrontEnd(hidden_dim=16, num_classes=4, pool_size=360,
                                              evidence_dim=8, selection_only=True)
        with torch.no_grad():
            self.frontend.representative_head[-1].weight.normal_(std=100)
        output = self.run_frontend()
        pool, selected = output['pool'], output['pool']['selected_local']
        self.assertTrue((selected >= 300).any())  # At least one originally excluded candidate enters.
        selected_ids = pool['ids'].gather(1, selected)
        torch.testing.assert_close(output['content'], gather(self.memory, selected_ids), rtol=0, atol=0)
        torch.testing.assert_close(output['boxes_unact'], gather(pool['coarse_unact'], selected), rtol=0, atol=0)
        self.assertFalse(output['content'].requires_grad)
        self.assertFalse(output['boxes_unact'].requires_grad)
        torch.testing.assert_close(output['enc_logits'], gather(self.logits, selected_ids), rtol=0, atol=0)
        torch.testing.assert_close(output['enc_boxes'], gather(pool['boxes'], selected), rtol=0, atol=0)
        self.assertIsNone(self.frontend.delta_content_head)
        self.assertIsNone(self.frontend.delta_box_head)
        self.assertFalse(any('delta_' in name for name, _ in self.frontend.named_parameters()))
        for key, shape in (('delta_content', (1, 300, 16)), ('delta_box', (1, 300, 4))):
            self.assertEqual(pool[key].shape, shape)
            self.assertFalse(pool[key].requires_grad)
            self.assertIsNone(pool[key].grad_fn)
            self.assertEqual(torch.count_nonzero(pool[key]).item(), 0)

    def test_selection_only_real_six_layer_dn_and_aux_gradient_boundaries(self):
        model = DFINEBoundaryQuery(nn.Identity(), FeatureEncoder(), tiny_decoder(num_denoising=4),
                                   hidden_dim=8, query_pool_size=360, query_evidence_dim=8,
                                   query_selection_only=True, checkpoint_strips=False).train()
        targets = [{'labels': torch.tensor([1]), 'boxes': torch.tensor([[.5, .5, .2, .2]])}]
        rng = torch.get_rng_state()
        with torch.no_grad():
            baseline = DFINEAllLayerStrip.forward(model, self.feature, targets)
        torch.set_rng_state(rng)
        output = model(self.feature, targets)
        for name in ('pred_boxes', 'pred_logits'):
            torch.testing.assert_close(output[name], baseline[name])
        self.assertTrue(model.frontend.selection_only)
        self.assertEqual(len(model.refiner.heads), 6)
        self.assertEqual(len(output['dn_outputs']), 6)
        self.assertGreater(output['dn_meta']['dn_num_split'][0], 0)
        self.assertEqual(output['enc_aux_outputs'][0]['pred_boxes'].shape[1], 300)
        optimizer = torch.optim.SGD(model.frontend.parameters(), lr=.1)
        for step in range(2):
            if step:
                output = model(self.feature, targets)
            detection_loss = (output['pred_logits'].square().mean()
                              + output['pre_outputs']['pred_boxes'].sum() * 1e-3
                              + output['enc_aux_outputs'][0]['pred_logits'].square().mean())
            detection_loss.backward(retain_graph=True)
            self.assertTrue(all(p.grad is None for p in model.frontend.parameters()))
            self.assertGreater(model.decoder.enc_score_head.weight.grad.abs().sum().item(), 0)
            pool = output['query_aux_outputs']
            auxiliary_loss = sum(torch.nn.functional.binary_cross_entropy_with_logits(
                pool[key], torch.ones_like(pool[key])) for key in ('exists_logits', 'representative_logits'))
            auxiliary_loss.backward()
            for head in (model.frontend.exists_head, model.frontend.representative_head):
                self.assertGreater(head[-1].weight.grad.abs().sum().item(), 0)
            if step:
                # Zero-initialized final heads open the upstream path after the first update.
                self.assertGreater(model.frontend.projection.weight.grad.abs().sum().item(), 0)
            optimizer.step()
            model.zero_grad(set_to_none=True)

    def test_force_original_selection_preserves_queries_and_encoder_detection(self):
        model = DFINEBoundaryQuery(nn.Identity(), FeatureEncoder(), tiny_decoder(),
                                   hidden_dim=8, query_pool_size=360, query_evidence_dim=8,
                                   query_selection_only=True, query_force_original_selection=True,
                                   checkpoint_strips=False)
        with torch.no_grad():
            model.frontend.representative_head[-1].weight.normal_(std=100)
        captured = {}

        def capture(_module, args, result):
            captured.update(memory=args[0], logits=args[1], initialized=result)

        handle = model.frontend.register_forward_hook(capture)
        self.addCleanup(handle.remove)
        self.assertTrue(model.query_force_original_selection)
        for training in (True, False):
            model.train(training)
            with torch.no_grad():
                baseline = DFINEAllLayerStrip.forward(model, self.feature)
            output = model(self.feature)
            initialized = captured['initialized']
            pool = initialized['pool']
            original_ids = captured['logits'].amax(-1).topk(300, dim=1).indices
            reranked = pool['score'].argsort(dim=1, descending=True, stable=True)[:, :300]
            self.assertTrue((reranked >= 300).any())
            torch.testing.assert_close(pool['selected_local'], torch.arange(300)[None])
            torch.testing.assert_close(pool['ids'][:, :300], original_ids)
            torch.testing.assert_close(initialized['content'], gather(captured['memory'], original_ids), rtol=0, atol=0)
            torch.testing.assert_close(initialized['boxes_unact'], pool['coarse_unact'][:, :300], rtol=0, atol=0)
            self.assertFalse(initialized['content'].requires_grad)
            self.assertFalse(initialized['boxes_unact'].requires_grad)
            self.assertIsNone(model.frontend.delta_content_head)
            self.assertIsNone(model.frontend.delta_box_head)
            torch.testing.assert_close(initialized['enc_logits'], gather(captured['logits'], original_ids), rtol=0, atol=0)
            torch.testing.assert_close(initialized['enc_boxes'], pool['boxes'][:, :300], rtol=0, atol=0)
            for name in ('pred_boxes', 'pred_logits'):
                torch.testing.assert_close(output[name], baseline[name])
            if training:
                encoder_output = output['enc_aux_outputs'][0]
                for name in ('pred_boxes', 'pred_logits'):
                    torch.testing.assert_close(encoder_output[name], baseline['enc_aux_outputs'][0][name])
                    self.assertTrue(encoder_output[name].requires_grad)
                sum(value.square().mean() for value in encoder_output.values()).backward()
                self.assertGreater(model.decoder.enc_score_head.weight.grad.abs().sum().item(), 0)
                self.assertGreater(model.decoder.enc_bbox_head.layers[-1].weight.grad.abs().sum().item(), 0)
                self.assertTrue(all(p.grad is None for p in model.frontend.parameters()))
            else:
                self.assertNotIn('query_aux_outputs', output)

    def test_force_original_selection_keeps_all_auxiliary_shared_gradients(self):
        model = DFINEBoundaryQuery(nn.Identity(), FeatureEncoder(), tiny_decoder(),
                                   hidden_dim=8, query_pool_size=360, query_evidence_dim=8,
                                   query_selection_only=True, query_force_original_selection=True,
                                   checkpoint_strips=False).train()
        criterion = BoundaryQueryCriterion(lambda _outputs, _targets: {})
        targets = [{'labels': torch.tensor([1]), 'boxes': torch.tensor([[.5, .5, .1, .1]])}]
        optimizer = torch.optim.SGD(model.frontend.parameters(), lr=.1)
        for step in range(2):
            output = model(self.feature)
            pool = output['query_aux_outputs']
            torch.testing.assert_close(pool['selected_local'], torch.arange(300)[None])
            for key in ('memory', 'logits', 'coarse_unact'):
                pool[key].retain_grad()
            losses = criterion(output, targets)
            self.assertEqual(set(losses), {'loss_query_exists', 'loss_query_rep', 'loss_query_relation'})
            for loss in losses.values():
                self.assertTrue(torch.isfinite(loss))
                self.assertGreater(loss.item(), 0)
            sum(losses.values()).backward()
            for head in (model.frontend.exists_head, model.frontend.representative_head, model.frontend.relation_head):
                self.assertGreater(head[-1].weight.grad.abs().sum().item(), 0)
            if step:
                # The first auxiliary update opens all zero-initialized score heads.
                for key in ('memory', 'logits', 'coarse_unact'):
                    self.assertGreater(pool[key].grad.abs().sum().item(), 0, key)
                for parameter in (model.frontend.projection.weight, model.decoder.enc_output[0].weight,
                                  model.decoder.enc_score_head.weight, model.decoder.enc_bbox_head.layers[-1].weight):
                    self.assertGreater(parameter.grad.abs().sum().item(), 0)
                self.assertGreater(self.feature.grad.abs().sum().item(), 0)
            optimizer.step()
            model.zero_grad(set_to_none=True)
            self.feature.grad = None

    def test_residual_head_gradients_and_full_pool_supervision(self):
        output = self.run_frontend()
        pool = output['pool']
        pool['exists_logits'].retain_grad()
        loss = output['content'].square().mean() + output['boxes_unact'].square().mean()
        loss += torch.nn.functional.binary_cross_entropy_with_logits(pool['exists_logits'], torch.ones_like(pool['exists_logits']))
        loss.backward()
        for head in (self.frontend.delta_content_head, self.frontend.delta_box_head):
            self.assertGreater(head[-1].weight.grad.abs().sum().item(), 0)
        selected = torch.zeros_like(pool['exists_logits'], dtype=torch.bool).scatter_(1, pool['selected_local'], True)
        self.assertTrue((pool['exists_logits'].grad[~selected] != 0).all())
        self.frontend.zero_grad(set_to_none=True)
        output = self.run_frontend()
        (output['content'].detach().square().mean() + output['boxes_unact'].detach().square().mean() + self.memory.sum() * 0).backward()
        self.assertTrue(all(p.grad is None for p in self.frontend.parameters()))

    def test_outside_samples_are_masked_and_tangent_normalized(self):
        frontend = BoundaryQueryFrontEnd(hidden_dim=1, num_classes=1, evidence_dim=1, normal=1)
        with torch.no_grad():
            frontend.projection.weight.fill_(1)
            frontend.projection.bias.zero_()
            frontend.boundary_encoder.weight.zero_()
            frontend.boundary_encoder.weight[0, 0] = 1
            frontend.boundary_encoder.bias.zero_()
        feature = torch.ones(1, 1, 8, 8)
        boxes = torch.tensor([[[0.5, 0.125, 0.5, 0.5], [-0.5, -0.5, 0.1, 0.1]]])
        z = frontend._boundary_evidence(feature, boxes, (64, 64))
        torch.testing.assert_close(z, torch.tensor([[[1.0], [0.0]]]))

    def test_bounded_local_neighbors_and_quality_competition(self):
        boxes = torch.tensor([[[.05, .05, .01, .01], [.06, .06, .01, .01], [.9, .9, .01, .01]]])
        ids, valid = self.frontend._local_neighbors(boxes, (640, 640))
        self.assertEqual(valid.sum(-1).tolist(), [[1, 1, 0]])
        self.assertEqual(ids[0, 0][valid[0, 0]].item(), 1)
        summary = self.frontend._relation_summary(torch.zeros(1, 2, 2), torch.tensor([[[True, True], [False, False]]]),
                                                  torch.tensor([[1., 1.]]), torch.tensor([[[0., 3.], [100., 100.]]]))
        torch.testing.assert_close(summary, torch.tensor([[[.5, 1.], [0., 0.]]]))

    def test_real_decoder_default_callback_and_dn_contract(self):
        decoder = tiny_decoder().train()
        dn_content, dn_boxes = torch.randn(1, 7, 16), torch.randn(1, 7, 4)
        baseline = decoder._get_decoder_input(self.memory, [[20, 20]], dn_content, dn_boxes)
        captured = {}

        def initialize(memory, logits, anchors, bbox_head, shapes):
            result = self.frontend(memory, logits, anchors, self.feature, bbox_head, shapes)
            captured.update(result)
            return result

        actual = decoder._get_decoder_input(self.memory, [[20, 20]], dn_content, dn_boxes, query_initializer=initialize)
        for index in (0, 1):
            torch.testing.assert_close(actual[index], baseline[index])
        for index in (2, 3):
            torch.testing.assert_close(actual[index][0], baseline[index][0])
            self.assertEqual(actual[index][0].shape[1], 300)
        self.assertEqual(actual[0].shape[1], 307)
        (actual[0].square().mean() + actual[1].square().mean()).backward()
        for head in (self.frontend.delta_content_head, self.frontend.delta_box_head):
            self.assertGreater(head[-1].weight.grad.abs().sum().item(), 0)
        decoder.eval()
        self.assertEqual(decoder._get_decoder_input(self.memory, [[20, 20]], query_initializer=initialize)[2:], ([], []))

    def test_model_registers_frontend_keeps_six_g5_heads_and_train_aux_only(self):
        decoder = tiny_decoder()
        model = DFINEBoundaryQuery(nn.Identity(), FeatureEncoder(), decoder, hidden_dim=8,
                                   query_pool_size=360, query_evidence_dim=8, checkpoint_strips=False)
        self.assertEqual(len(model.refiner.heads), 6)
        self.assertIn('frontend.delta_box_head.2.weight', model.state_dict())
        # Exercise real six-layer decoder/G5 forward with one small CPU image.
        model.train()
        with torch.no_grad():
            baseline = DFINEAllLayerStrip.forward(model, self.feature)
        output = model(self.feature)
        for name in ('pred_boxes', 'pred_logits'):
            torch.testing.assert_close(output[name], baseline[name])
        self.assertEqual(output['query_aux_outputs']['boxes'].shape, (1, 360, 4))
        self.assertEqual(output['enc_aux_outputs'][0]['pred_boxes'].shape, (1, 300, 4))
        self.assertEqual(output['pred_boxes'].shape, (1, 300, 4))
        self.assertFalse(model.encoder._forward_hooks)
        self.assertNotIn('_get_decoder_input', decoder.__dict__)
        (output['pred_logits'].square().mean() + output['pre_outputs']['pred_boxes'].sum() * 1e-3).backward()
        for head in (model.frontend.delta_content_head, model.frontend.delta_box_head):
            self.assertGreater(head[-1].weight.grad.abs().sum().item(), 0)
        copy.deepcopy(model)
        model.eval()
        with torch.no_grad():
            self.assertNotIn('query_aux_outputs', model(self.feature))


if __name__ == '__main__':
    unittest.main()
