import unittest

import torch
from torch import nn

from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd
from src.zoo.dfine.dfine_criterion import DFINECriterion
from src.zoo.dfine.matcher import HungarianMatcher
from tools.train_boundary_query import criterion_inputs
from tools.c_final_quality import CFinalQualityContext


class TinyQualityDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.frontend = BoundaryScoreFrontEnd(hidden_dim=16, num_classes=3,
            pool_size=400, evidence_dim=4, export_boundary_evidence=True)
        self.decoder = nn.Module()
        self.decoder.enc_score_head = nn.Linear(16, 3)
        self.bbox = nn.Linear(16, 4)
        self.final_score = nn.Linear(16, 3)
        self.final_box = nn.Linear(16, 4)
        self.memory = nn.Parameter(torch.randn(1, 400, 16))
        self.feature = nn.Parameter(torch.randn(1, 16, 20, 20))
        self.register_buffer('anchors', torch.randn(1, 400, 4))
        nn.init.normal_(self.frontend.delta_projection.weight, std=.2)
        self.last_pool = None

    def forward(self):
        head = self.decoder.enc_score_head
        front = self.frontend(self.memory, head(self.memory), self.anchors,
            self.feature, self.bbox, head, [(20, 20)])
        pool = self.last_pool = front['pool']
        logits = self.final_score(front['content'])
        boxes = self.final_box(front['content']).sigmoid()
        def pred(shift=0.):
            return dict(pred_logits=logits + shift, pred_boxes=boxes.clone())
        return dict(pred(), aux_outputs=[pred(.05)], pre_outputs=pred(-.05),
            enc_aux_outputs=[dict(pred_logits=pool['logits'], pred_boxes=pool['boxes'])],
            enc_meta=dict(class_agnostic=False, selected_indices=pool['selected_local']),
            up=logits.new_tensor(1.), reg_scale=logits.new_tensor(4.))


def cast_for_criterion(output):
    # Force identity-changing casts on both main and encoder tensors, as AMP preprocessing does.
    def cast(value):
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            return value.double()
        if isinstance(value, dict): return {k: cast(v) for k, v in value.items()}
        if isinstance(value, list): return [cast(v) for v in value]
        return value
    return criterion_inputs(cast(output))


class FinalQualityTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = TinyQualityDetector()
        self.criterion = DFINECriterion(
            HungarianMatcher(dict(cost_class=2, cost_bbox=5, cost_giou=2), use_focal_loss=True),
            weight_dict=dict(loss_vfl=1.3, loss_bbox=5, loss_giou=2),
            losses=['vfl', 'boxes'], alpha=.75, num_classes=3)
        self.targets = [dict(labels=torch.tensor([0, 2]),
            boxes=torch.tensor([[.25, .3, .2, .15], [.65, .7, .1, .2]]))]

    def test_control_preserves_all_original_losses_and_gradients(self):
        parameters = tuple(self.model.parameters())
        original = self.criterion(cast_for_criterion(self.model()), self.targets)
        old_grad = torch.autograd.grad(sum(original.values()), parameters)
        with CFinalQualityContext(self.model, self.criterion, weight=0) as context:
            actual = self.criterion(cast_for_criterion(self.model()), self.targets)
            new_grad = torch.autograd.grad(sum(actual.values()), parameters)
            self.assertEqual(float(actual['loss_c_final_quality']), 0)
            self.assertEqual(context.report()['criterion_calls'], 1)
        self.assertEqual(set(actual)-set(original), {'loss_c_final_quality'})
        for key in original:
            self.assertTrue(torch.equal(actual[key], original[key]), key)
        for a, b in zip(old_grad, new_grad):
            self.assertTrue(torch.equal(a, b))

    def test_auxiliary_reuses_matching_and_only_reaches_c_score_parameters(self):
        original = self.criterion(cast_for_criterion(self.model()), self.targets)
        matches = []
        handle = self.criterion.matcher.register_forward_hook(lambda *args: matches.append(1))
        original_vfl = self.criterion.loss_labels_vfl
        with CFinalQualityContext(self.model, self.criterion, weight=.1) as context:
            output = cast_for_criterion(self.model())
            loss = self.criterion(output, self.targets)
            self.assertEqual(len(matches), 4)
            self.assertEqual(context.last_stats['selected_queries'], 300)
            self.assertEqual(context.last_stats['pool_queries'], 400)
            self.assertEqual(context.last_stats['final_positives'], 2)
            self.assertGreater(context.last_stats['changed_gt_candidate'], 0)
            self.assertTrue(torch.equal(loss['loss_c_final_quality'], .1 * context.last_auxiliary))
            names, parameters = zip(*self.model.named_parameters())
            outside = (output['pred_boxes'], output['pred_logits'], self.model.last_pool['base_logits'],
                       self.model.last_pool['boxes'])
            gradients = torch.autograd.grad(context.last_auxiliary, parameters + outside,
                                            retain_graph=True, allow_unused=True)
            for name, gradient in zip(names, gradients[:len(names)]):
                allowed = name.startswith(('frontend.boundary_encoder.', 'frontend.fusion.',
                                           'frontend.delta_projection.'))
                if allowed:
                    self.assertIsNotNone(gradient, name)
                    self.assertTrue(bool(torch.isfinite(gradient).all()))
                    self.assertGreater(float(gradient.norm()), 0., name)
                else:
                    self.assertIsNone(gradient, name)
            self.assertTrue(all(g is None for g in gradients[len(names):]))
            for key in original:
                self.assertTrue(torch.equal(loss[key], original[key]), key)
            # Explicit teacher check: final one-to-one matcher, final detached IoU, selected C logits.
            final_indices = self.criterion.matcher(output, self.targets)['indices']
            selected = self.model.last_pool['selected_local']
            selected_logits = self.model.last_pool['logits'].gather(1, selected[..., None].expand(-1, -1, 3))
            expected = original_vfl(dict(pred_logits=selected_logits, pred_boxes=output['pred_boxes'].detach()),
                                    self.targets, final_indices, 2)['loss_vfl']
            torch.testing.assert_close(context.last_auxiliary, expected, rtol=1e-5, atol=1e-6)
            encoder_indices = self.criterion.matcher(output['enc_aux_outputs'][0], self.targets)['indices']
            mapped = []
            for image, (source, destination) in enumerate(encoder_indices):
                lookup = {int(pool_id): q for q, pool_id in enumerate(selected[image])}
                pairs = [(lookup[int(s)], int(t)) for s, t in zip(source, destination) if int(s) in lookup]
                mapped.append((torch.tensor([s for s, _ in pairs], dtype=torch.long),
                               torch.tensor([t for _, t in pairs], dtype=torch.long)))
            coarse = self.model.last_pool['boxes'].gather(1, selected[..., None].expand(-1, -1, 4))
            selected_expected = original_vfl(dict(pred_logits=selected_logits, pred_boxes=coarse),
                self.targets, mapped, 2)['loss_vfl']
            torch.testing.assert_close(context.last_selected_original, selected_expected,
                                       rtol=1e-5, atol=1e-6)
        handle.remove()

    def test_unselected_evidence_does_not_affect_auxiliary(self):
        with CFinalQualityContext(self.model, self.criterion, weight=.1) as context:
            first = cast_for_criterion(self.model())
            selected = self.model.last_pool['selected_local']
            before = context._evidence.clone()
            mask = torch.ones(before.shape[:2], dtype=torch.bool)
            mask.scatter_(1, selected.cpu(), False)
            context._evidence[mask] += 100.
            self.criterion(first, self.targets)
            changed = context.last_auxiliary.detach().clone()
            self.criterion(cast_for_criterion(self.model()), self.targets)
            self.assertTrue(torch.equal(changed, context.last_auxiliary))

    def test_empty_gt_and_context_cleanup(self):
        empty = [dict(labels=torch.empty(0, dtype=torch.long), boxes=torch.empty(0, 4))]
        old_method = self.criterion.loss_labels_vfl
        keys = set(self.model.state_dict())
        with CFinalQualityContext(self.model, self.criterion, weight=.1) as context:
            output = cast_for_criterion(self.model())
            losses = self.criterion(output, empty)
            self.assertTrue(all(bool(torch.isfinite(v)) for v in losses.values()))
            self.assertEqual(context.last_stats['final_positives'], 0)
            with self.assertRaisesRegex(RuntimeError, 'frontend'):
                self.criterion(output, empty)
        self.assertEqual(old_method, self.criterion.loss_labels_vfl)
        self.assertEqual(keys, set(self.model.state_dict()))
        self.assertEqual(len(self.model.frontend._forward_hooks), 0)
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with CFinalQualityContext(self.model, self.criterion, weight=.1):
                self.model()
                raise RuntimeError('intentional')
        self.assertEqual(old_method, self.criterion.loss_labels_vfl)
        self.assertEqual(len(self.model.frontend.boundary_encoder._forward_pre_hooks), 0)


if __name__ == '__main__':
    unittest.main()
