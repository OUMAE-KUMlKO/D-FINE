import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector


class CQualityRankHeadTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.model = TinyPoolDetector()
        self.model.frontend.export_boundary_spatial = True

    def test_zero_initialization_preserves_predictions_and_sampling(self):
        from tools.c_quality_rank_head import install_quality_rank_head
        with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sampler:
            before = self.model()
            before_pool = self.model.last_pool
            calls = sampler.call_count
            head = install_quality_rank_head(self.model)
            after = self.model()
            self.assertEqual(sampler.call_count, 2 * calls)
        self.assertEqual(sum(p.numel() for p in head.parameters()), 5)
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(torch.equal(before[key], after[key]), key)
        for key, value in before_pool.items():
            self.assertTrue(torch.equal(value, self.model.last_pool[key]), key)
        with torch.no_grad():
            result = head(torch.randn(1, 3), torch.randn(1, 3, 4))
        self.assertFalse(result.requires_grad)

    def test_changed_ranking_preserves_pool_logits_and_selected_q_evidence(self):
        from tools.c_quality_rank_head import install_quality_rank_head
        head = install_quality_rank_head(self.model.frontend)
        head.enabled = False
        self.model()
        original = self.model.last_pool
        encoded_inputs = []
        handle = self.model.frontend.boundary_encoder.register_forward_pre_hook(
            lambda _module, args: encoded_inputs.append(args[0]))
        with torch.no_grad():
            head.projection.weight.copy_(torch.tensor([[1000., -1000., 500., -500.]]))
        head.enabled = True
        with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sampler:
            self.model()
            self.assertEqual(sampler.call_count, 1)
        handle.remove()
        changed = self.model.last_pool
        self.assertFalse(torch.equal(original['selected_local'], changed['selected_local']))
        self.assertTrue(torch.equal(original['logits'], changed['logits']))
        selected = changed['selected_local']
        expected = encoded_inputs[0].gather(1, selected[..., None].expand(-1, -1, 48))
        self.assertTrue(torch.equal(expected, changed['selected_boundary_evidence'].flatten(2)))
        head.enabled = False
        self.model()
        self.assertTrue(torch.equal(original['selected_local'], self.model.last_pool['selected_local']))

    def test_auxiliary_gradient_reaches_only_head_and_remains_fp32(self):
        from tools.c_quality_rank_head import install_quality_rank_head, scalar_quality_vfl
        head = install_quality_rank_head(self.model)
        captured = []
        handle = head.register_forward_hook(lambda _module, _args, output: captured.append(output))
        self.model()
        handle.remove()
        selected = self.model.last_pool['selected_local']
        scores = captured[0].gather(1, selected)
        quality = torch.zeros_like(scores)
        quality[:, :3] = .7
        scalar_quality_vfl(scores, quality, quality > 0, 3).backward()
        self.assertGreater(float(head.projection.weight.grad.norm()), 0.)
        for name, parameter in self.model.named_parameters():
            if 'quality_rank_head' not in name:
                self.assertIsNone(parameter.grad, name)
        base = torch.randn(1, 3, requires_grad=True)
        evidence = torch.randn(1, 3, 4, requires_grad=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            value = head(base, evidence)
        self.assertEqual(value.dtype, torch.float32)
        value.sum().backward()
        self.assertIsNone(base.grad)
        self.assertIsNone(evidence.grad)

    def test_final_iou_targets_are_detached_and_unmatched_queries_stay_zero(self):
        from tools.c_quality_rank_head import final_quality_targets
        boxes = torch.tensor([[[.5, .5, .2, .2], [.2, .2, .1, .1],
                               [.5, .5, .1, .2]]], requires_grad=True)
        targets = [dict(boxes=torch.tensor([[.5, .5, .2, .2]], requires_grad=True))]
        quality, positive = final_quality_targets(dict(pred_boxes=boxes), targets,
            [(torch.tensor([2]), torch.tensor([0]))])
        torch.testing.assert_close(quality, torch.tensor([[0., 0., .5]]))
        self.assertTrue(torch.equal(positive, torch.tensor([[False, False, True]])))
        self.assertFalse(quality.requires_grad)
        self.assertFalse(positive.requires_grad)

    def test_scalar_vfl_excludes_unselected_candidates_and_detaches_targets(self):
        from tools.c_quality_rank_head import scalar_quality_vfl
        pool_logits = torch.tensor([[.2, -.4, .8, -.7]], requires_grad=True)
        selected = torch.tensor([[0, 2]])
        logits = pool_logits.gather(1, selected)
        quality = torch.tensor([[.6, 0.]], requires_grad=True)
        positive = torch.tensor([[True, False]])
        loss = scalar_quality_vfl(logits, quality, positive, 2)
        weight = torch.tensor([[.6, .75 * torch.sigmoid(torch.tensor(.8)).square()]])
        expected = (F.binary_cross_entropy_with_logits(logits, quality.detach(),
                    reduction='none') * weight).sum() / 2
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNone(quality.grad)
        self.assertTrue(torch.equal(pool_logits.grad[:, [1, 3]], torch.zeros(1, 2)))
        self.assertGreater(float(pool_logits.grad[:, [0, 2]].abs().sum()), 0.)

    def test_joint_zero_initialization_preserves_predictions(self):
        from tools.c_quality_rank_head import CQualityRankHead, install_quality_rank_head
        original = self.model()
        selected = self.model.last_pool['selected_local'].clone()
        head = install_quality_rank_head(self.model, mode='joint_mlp')
        current = self.model()
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(torch.equal(original[key], current[key]), key)
        self.assertTrue(torch.equal(selected, self.model.last_pool['selected_local']))
        self.assertEqual(sum(p.numel() for p in head.parameters()), 705)
        full_head = CQualityRankHead(32, hidden_dim=256, mode='joint_mlp')
        self.assertEqual(sum(p.numel() for p in full_head.parameters()), 9281)

    def test_joint_changes_selection_and_detaches_candidate_semantics(self):
        from tools.c_quality_rank_head import install_quality_rank_head, scalar_quality_vfl
        head = install_quality_rank_head(self.model, mode='joint_mlp')
        head.enabled = False
        self.model()
        original = self.model.last_pool
        head.enabled = True
        with torch.no_grad():
            head.projection[-1].weight.copy_(torch.linspace(-100., 100., 32)[None])
        captured = []
        handle = head.register_forward_hook(lambda _module, args, output: captured.append((args, output)))
        with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sampler:
            self.model()
            self.assertEqual(sampler.call_count, 1)
        handle.remove()
        pool = self.model.last_pool
        self.assertFalse(torch.equal(original['selected_local'], pool['selected_local']))
        self.assertTrue(torch.equal(original['logits'], pool['logits']))
        self.assertTrue(torch.equal(captured[0][0][2], pool['memory']))
        logits = captured[0][1].gather(1, pool['selected_local'])
        quality = torch.full_like(logits, .5)
        scalar_quality_vfl(logits, quality, torch.ones_like(logits, dtype=torch.bool), 300).backward()
        self.assertGreater(float(head.projection[0].weight.grad.norm()), 0.)
        self.assertGreater(float(head.projection[-1].weight.grad.norm()), 0.)
        for name, parameter in self.model.named_parameters():
            if 'quality_rank_head' not in name:
                self.assertIsNone(parameter.grad, name)
        base, evidence, memory = torch.randn(1, 2), torch.randn(1, 2, 4), torch.randn(1, 2, 16)
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            value = head(base, evidence, memory)
        self.assertEqual(value.dtype, torch.float32)
        self.assertFalse(value.requires_grad)

    def test_class_joint_zero_identity_and_classwise_ranking(self):
        from tools.c_quality_rank_head import CQualityRankHead, install_quality_rank_head
        before = self.model()
        original_pool = self.model.last_pool
        head = install_quality_rank_head(self.model, mode='joint_class_mlp')
        after = self.model()
        self.assertTrue(head.class_aware)
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(torch.equal(before[key], after[key]), key)
        self.assertTrue(torch.equal(original_pool['selected_local'], self.model.last_pool['selected_local']))
        full_head = CQualityRankHead(32, hidden_dim=256, mode='joint_class_mlp', num_classes=10)
        self.assertEqual(sum(p.numel() for p in full_head.parameters()), 9578)
        with torch.no_grad():
            head.projection[-1].bias.copy_(torch.tensor([5., -5., 0.]))
        ranked = []
        handle = head.register_forward_hook(lambda _module, args, output: ranked.append((args, output)))
        self.model()
        handle.remove()
        current = self.model.last_pool
        self.assertEqual(ranked[0][1].shape, (1, 400, 3))
        expected_logits = original_pool['logits'].detach() + torch.tensor([5., -5., 0.])
        self.assertTrue(torch.equal(expected_logits, ranked[0][1]))
        expected_selection = expected_logits.amax(-1).argsort(dim=1, descending=True, stable=True)[:, :300]
        self.assertTrue(torch.equal(expected_selection, current['selected_local']))
        self.assertFalse(torch.equal(original_pool['selected_local'], current['selected_local']))
        self.assertTrue(torch.equal(original_pool['logits'], current['logits']))

    def test_class_joint_final_vfl_gradient_is_isolated(self):
        from src.zoo.dfine.dfine_criterion import DFINECriterion
        from tools.c_quality_rank_head import install_quality_rank_head
        head = install_quality_rank_head(self.model, mode='joint_class_mlp')
        captured = []
        handle = head.register_forward_hook(lambda _module, _args, output: captured.append(output))
        output = self.model()
        handle.remove()
        selected = self.model.last_pool['selected_local']
        logits = captured[0].gather(1, selected[..., None].expand(-1, -1, 3))
        targets = [dict(labels=torch.tensor([0, 2]), boxes=output['pred_boxes'][0, :2].detach())]
        indices = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
        criterion = DFINECriterion(matcher=None, weight_dict={}, losses=['vfl'], alpha=.75, num_classes=3)
        loss = criterion.loss_labels_vfl(dict(pred_logits=logits,
            pred_boxes=output['pred_boxes'].detach()), targets, indices, 2)['loss_vfl']
        loss.backward()
        self.assertGreater(float(head.projection[-1].weight.grad.norm()), 0.)
        for name, parameter in self.model.named_parameters():
            if 'quality_rank_head' not in name:
                self.assertIsNone(parameter.grad, name)

    def test_raw_joint_identity_evidence_mapping_and_parameter_counts(self):
        from tools.c_quality_rank_head import CQualityRankHead, install_quality_rank_head
        original = self.model()
        original_pool = self.model.last_pool
        head = install_quality_rank_head(self.model, mode='joint_raw_mlp')
        self.assertTrue(head.raw_evidence)
        self.assertFalse(head.class_aware)
        encoded, rank_inputs = [], []
        handles = [self.model.frontend.boundary_encoder.register_forward_pre_hook(
            lambda _module, args: encoded.append(args[0])),
            head.register_forward_pre_hook(lambda _module, args: rank_inputs.append(args))]
        with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sampler:
            current = self.model()
            self.assertEqual(sampler.call_count, 1)
        for handle in handles:
            handle.remove()
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(torch.equal(original[key], current[key]), key)
        self.assertTrue(torch.equal(original_pool['logits'], self.model.last_pool['logits']))
        self.assertEqual(rank_inputs[0][1].shape, (1, 400, 48))
        self.assertTrue(torch.equal(encoded[0], rank_inputs[0][1]))
        self.assertTrue(torch.equal(self.model.last_pool['memory'], rank_inputs[0][2]))
        expected_counts = dict(boundary_linear=33, joint_mlp=9281,
                               joint_class_mlp=9578, joint_raw_mlp=20545)
        for mode, expected in expected_counts.items():
            full_head = CQualityRankHead(32, hidden_dim=256, mode=mode, num_classes=10)
            self.assertEqual(sum(p.numel() for p in full_head.parameters()), expected, mode)
            self.assertEqual(full_head.raw_evidence, mode == 'joint_raw_mlp')

    def test_raw_joint_auxiliary_gradient_reaches_only_head(self):
        from tools.c_quality_rank_head import install_quality_rank_head, scalar_quality_vfl
        head = install_quality_rank_head(self.model, mode='joint_raw_mlp')
        with torch.no_grad():
            head.projection[-1].weight.fill_(.1)
        captured = []
        handle = head.register_forward_hook(lambda _module, _args, output: captured.append(output))
        self.model()
        handle.remove()
        logits = captured[0].gather(1, self.model.last_pool['selected_local'])
        quality = torch.full_like(logits, .5)
        scalar_quality_vfl(logits, quality, torch.ones_like(logits, dtype=torch.bool), 300).backward()
        self.assertGreater(float(head.projection[0].weight.grad.norm()), 0.)
        self.assertGreater(float(head.projection[-1].weight.grad.norm()), 0.)
        for name, parameter in self.model.named_parameters():
            if 'quality_rank_head' not in name:
                self.assertIsNone(parameter.grad, name)


if __name__ == '__main__':
    unittest.main()
