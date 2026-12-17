import unittest

import torch
from torch import nn

from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd
from src.zoo.dfine.dfine_criterion import DFINECriterion
from src.zoo.dfine.matcher import HungarianMatcher
from tools.train_boundary_query import criterion_inputs


class TinyPoolDetector(nn.Module):
    """Real C frontend; small deterministic predictions exercise the full criterion."""
    def __init__(self):
        super().__init__()
        self.frontend = BoundaryScoreFrontEnd(hidden_dim=16, num_classes=3,
            pool_size=400, evidence_dim=4, export_boundary_evidence=True)
        self.score = nn.Linear(16, 3)
        self.bbox = nn.Linear(16, 4)
        self.memory = nn.Parameter(torch.randn(1, 400, 16))
        self.feature = nn.Parameter(torch.randn(1, 16, 20, 20))
        self.register_buffer('anchors', torch.randn(1, 400, 4))
        nn.init.normal_(self.frontend.delta_projection.weight, std=.4)
        self.last_pool = None

    def forward(self):
        front = self.frontend(self.memory, self.score(self.memory), self.anchors,
            self.feature, self.bbox, self.score, [(20, 20)])
        pool = self.last_pool = front['pool']
        selected = pool['selected_local']
        logits = pool['logits'].gather(1, selected[..., None].expand(-1, -1, 3))
        boxes = pool['boxes'].gather(1, selected[..., None].expand(-1, -1, 4))
        def prediction(shift=0., count=300):
            return dict(pred_logits=logits[:, :count] + shift, pred_boxes=boxes[:, :count].clone())
        return dict(prediction(), aux_outputs=[prediction(.05)], pre_outputs=prediction(-.05),
            enc_aux_outputs=[dict(pred_logits=pool['logits'], pred_boxes=pool['boxes'])],
            enc_meta=dict(class_agnostic=False, selected_indices=selected),
            dn_outputs=[prediction(.1, 4)], dn_pre_outputs=prediction(-.1, 4),
            dn_meta=dict(dn_positive_idx=[torch.tensor([0, 1])], dn_num_group=1),
            up=logits.new_tensor(1.), reg_scale=logits.new_tensor(4.))


class CNativeScoreAnchorTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        # Double frontend -> FP32 criterion simulates the identity change from AMP casts.
        self.model = TinyPoolDetector().double()
        self.criterion = DFINECriterion(
            HungarianMatcher(dict(cost_class=2, cost_bbox=5, cost_giou=2), use_focal_loss=True),
            weight_dict=dict(loss_vfl=1.3, loss_bbox=5, loss_giou=2),
            losses=['vfl', 'boxes'], alpha=.75, num_classes=3)
        self.targets = [dict(labels=torch.tensor([0, 2]),
            boxes=torch.tensor([[.25, .3, .2, .15], [.65, .7, .1, .2]]))]

    def test_zero_weight_preserves_every_loss_and_gradient_exactly(self):
        from tools.c_native_score_anchor import CNativeScoreAnchor
        parameters = list(self.model.parameters())
        original = self.criterion(criterion_inputs(self.model()), self.targets)
        original_gradients = torch.autograd.grad(sum(original.values()), parameters)
        with CNativeScoreAnchor(self.model, self.criterion, weight=0) as anchor:
            current = self.criterion(criterion_inputs(self.model()), self.targets)
            current_gradients = torch.autograd.grad(sum(current.values()), parameters)
            self.assertEqual(anchor.last_stats['encoder_calls'], 1)
        self.assertEqual(original.keys(), current.keys())
        for key in original:
            self.assertTrue(torch.equal(original[key], current[key]), key)
        for first, second in zip(original_gradients, current_gradients):
            self.assertTrue(torch.equal(first, second))

    def test_half_weight_changes_only_encoder_vfl_with_same_matching(self):
        from tools.c_native_score_anchor import CNativeScoreAnchor
        native = self.criterion(criterion_inputs(self.model()), self.targets)
        matcher_calls = []
        handle = self.criterion.matcher.register_forward_hook(lambda *args: matcher_calls.append(1))
        native_method = self.criterion.loss_labels_vfl
        with CNativeScoreAnchor(self.model, self.criterion, weight=.5) as anchor:
            outputs = criterion_inputs(self.model())
            base = self.model.last_pool['base_logits']
            self.assertIsNot(outputs['enc_aux_outputs'][0]['pred_logits'], self.model.last_pool['logits'])
            current = self.criterion(outputs, self.targets)
            self.assertEqual(len(matcher_calls), 4)  # final, aux, pre, encoder; no new match
            self.assertEqual(anchor.last_stats['encoder_calls'], 1)
            encoder = outputs['enc_aux_outputs'][0]
            indices = self.criterion.matcher(encoder, self.targets)['indices']
            corrected = native_method(encoder, self.targets, indices, 2)['loss_vfl']
            raw = native_method(dict(encoder, pred_logits=base.float()), self.targets, indices, 2)['loss_vfl']
            expected = (.5 * corrected + .5 * raw) * self.criterion.weight_dict['loss_vfl']
            self.assertTrue(torch.equal(current['loss_vfl_enc_0'], expected))
            actual_gradient = torch.autograd.grad(current['loss_vfl_enc_0'], base, retain_graph=True)[0]
            expected_gradient = torch.autograd.grad(expected, base, retain_graph=True)[0]
            torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)
            corrected_gradient = torch.autograd.grad(corrected * 1.3, base)[0]
            self.assertGreater(float((actual_gradient-corrected_gradient).norm()), 0.)
        handle.remove()
        for key in native:
            if key != 'loss_vfl_enc_0':
                self.assertTrue(torch.equal(native[key], current[key]), key)

    def test_restore_after_exception_and_reject_reusing_consumed_capture(self):
        from tools.c_native_score_anchor import CNativeScoreAnchor
        method = self.criterion.loss_labels_vfl
        state_keys = set(self.model.state_dict())
        hooks = (len(self.model.frontend._forward_hooks), len(self.criterion._forward_pre_hooks),
                 len(self.criterion._forward_hooks))
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with CNativeScoreAnchor(self.model, self.criterion, weight=.5):
                self.model()
                raise RuntimeError('intentional')
        self.assertEqual(self.criterion.loss_labels_vfl, method)
        self.assertNotIn('loss_labels_vfl', vars(self.criterion))
        self.assertEqual(set(self.model.state_dict()), state_keys)
        self.assertEqual(hooks, (len(self.model.frontend._forward_hooks),
            len(self.criterion._forward_pre_hooks), len(self.criterion._forward_hooks)))
        with CNativeScoreAnchor(self.model, self.criterion, weight=.5):
            outputs = criterion_inputs(self.model())
            self.criterion(outputs, self.targets)
            with self.assertRaisesRegex(RuntimeError, 'frontend'):
                self.criterion(outputs, self.targets)


if __name__ == '__main__':
    unittest.main()
