"""Query-conditioned content reuses C evidence without changing selection."""

import copy
import inspect
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import BoundaryScoreFrontEnd, DFINEBoundaryScore
from tests.test_query_content_model import FeatureEncoder, frontend_case, tiny_decoder


def conditioned_frontend(**kwargs):
    assert 'content_query_conditioned' in inspect.signature(BoundaryScoreFrontEnd).parameters
    return BoundaryScoreFrontEnd(use_query_content=True, content_query_conditioned=True, **kwargs)


def conditioned_case():
    original, _, run, inputs = frontend_case()
    content = conditioned_frontend(hidden_dim=16, num_classes=4, pool_size=360,
                                   evidence_dim=8, query_conditioned=True)
    missing, unexpected = content.load_state_dict(original.state_dict(), strict=False)
    assert missing and all(key.startswith('content_head.') for key in missing)
    assert not unexpected
    return original, content, run, inputs


class QueryConditionedContentTests(unittest.TestCase):
    def test_shape_parameter_count_zero_initialization_and_independent_flag(self):
        content = conditioned_frontend()
        head = content.content_head
        self.assertNotIsInstance(head, nn.Sequential)
        self.assertEqual(head.evidence_norm.normalized_shape, (384,))
        self.assertEqual((head.input_projection.in_features, head.input_projection.out_features), (384, 32))
        self.assertIsInstance(head.activation, nn.GELU)
        self.assertEqual((head.output_projection.in_features, head.output_projection.out_features), (32, 256))
        self.assertEqual(head.query_norm.normalized_shape, (256,))
        self.assertEqual((head.query_gate.in_features, head.query_gate.out_features), (256, 32))
        self.assertEqual(sum(parameter.numel() for parameter in head.parameters()), 30272)
        for module in (head.output_projection, head.query_gate):
            self.assertEqual(module.weight.count_nonzero(), 0)
            self.assertEqual(module.bias.count_nonzero(), 0)
        self.assertTrue(content.content_query_conditioned)
        self.assertFalse(content.query_conditioned)
        self.assertIsNone(content.query_gate)
        original = BoundaryScoreFrontEnd()
        self.assertFalse(original.content_query_conditioned)
        self.assertTrue(all(key.startswith('content_head.') for key in
                            set(content.state_dict()) - set(original.state_dict())))
        self.assertFalse(inspect.signature(DFINEBoundaryScore).parameters['content_query_conditioned'].default)

    def test_conditioning_requires_content_head(self):
        self.assertIn('content_query_conditioned', inspect.signature(BoundaryScoreFrontEnd).parameters)
        with self.assertRaisesRegex(ValueError, 'use_query_content'):
            BoundaryScoreFrontEnd(content_query_conditioned=True)

    def test_same_seed_preserves_c_and_unconditioned_evidence_initialization(self):
        torch.manual_seed(8)
        unconditioned = BoundaryScoreFrontEnd(use_query_content=True)
        torch.manual_seed(8)
        conditioned = conditioned_frontend()
        for name, value in unconditioned.state_dict().items():
            if not name.startswith('content_head.'):
                torch.testing.assert_close(conditioned.state_dict()[name], value, rtol=0, atol=0)
        for old, new in ((unconditioned.content_head[0], conditioned.content_head.evidence_norm),
                         (unconditioned.content_head[1], conditioned.content_head.input_projection),
                         (unconditioned.content_head[3], conditioned.content_head.output_projection)):
            for name, value in old.state_dict().items():
                torch.testing.assert_close(new.state_dict()[name], value, rtol=0, atol=0)
        # A unit gate recovers the old mapping even after its output layer opens.
        with torch.no_grad():
            unconditioned.content_head[-1].weight.normal_(std=.1)
            conditioned.content_head.output_projection.load_state_dict(unconditioned.content_head[-1].state_dict())
        evidence, query = torch.randn(2, 3, 384), torch.randn(2, 3, 256)
        torch.testing.assert_close(conditioned.content_head(evidence, query),
                                   unconditioned.content_head(evidence), rtol=0, atol=0)

    def test_zero_content_exactly_preserves_nonzero_c(self):
        original, content, run, _ = conditioned_case()
        reference, actual = run(original), run(content)
        self.assertGreater(reference['pool']['boundary_delta'].count_nonzero(), 0)
        for key in ('content', 'boxes_unact', 'enc_logits', 'enc_boxes'):
            torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)
        for key, value in reference['pool'].items():
            torch.testing.assert_close(actual['pool'][key], value, rtol=0, atol=0)
        self.assertEqual(actual['pool']['selected_evidence'].shape, (2, 300, 4, 3, 8))
        self.assertFalse(actual['pool']['selected_evidence'].requires_grad)
        self.assertEqual(actual['pool']['content_delta'].count_nonzero(), 0)
        self.assertTrue(actual['content'].requires_grad)
        self.assertFalse(actual['boxes_unact'].requires_grad)

    def test_nonzero_content_preserves_selection_boxes_and_disable_restores_c(self):
        original, content, run, _ = conditioned_case()
        with torch.no_grad():
            content.content_head.output_projection.weight.normal_(std=.1)
            content.content_head.output_projection.bias.fill_(.2)
            content.content_head.query_gate.weight.normal_(std=.1)
        reference, actual = run(original), run(content)
        for key in ('boxes_unact', 'enc_logits', 'enc_boxes'):
            torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)
        for key, value in reference['pool'].items():
            torch.testing.assert_close(actual['pool'][key], value, rtol=0, atol=0)
        delta = content.content_head(actual['pool']['selected_evidence'].flatten(2), reference['content'])
        torch.testing.assert_close(actual['content'], reference['content'] + delta, rtol=0, atol=0)
        self.assertGreater(delta.count_nonzero(), 0)
        state = copy.deepcopy(content.state_dict())
        content.content_enabled = False
        disabled = run(content)
        torch.testing.assert_close(disabled['content'], reference['content'], rtol=0, atol=0)
        self.assertFalse(disabled['content'].requires_grad)
        for name, value in state.items():
            torch.testing.assert_close(content.state_dict()[name], value, rtol=0, atol=0)

    def test_same_evidence_different_queries_change_delta_after_gate_opens(self):
        head = conditioned_frontend().content_head
        with torch.no_grad():
            head.output_projection.weight.normal_(std=.1)
            head.query_gate.weight.normal_(std=.1)
        evidence = torch.randn(1, 2, 384)
        query = torch.randn(1, 2, 256)
        self.assertFalse(torch.equal(head(evidence, query), head(evidence, -query)))

    def test_content_reuses_one_projection_and_grid_sample(self):
        _, content, run, _ = conditioned_case()
        captured = []
        handle = content.projection.register_forward_hook(lambda *_: captured.append(True))
        try:
            with patch('src.zoo.dfine.boundary_score.F.grid_sample', wraps=F.grid_sample) as sample:
                run(content)
        finally:
            handle.remove()
        self.assertEqual(len(captured), 1)
        self.assertEqual(sample.call_count, 1)

    def test_three_updates_open_query_gate_then_query_norm_without_c_gradients(self):
        _, content, run, inputs = conditioned_case()
        head = content.content_head
        optimizer = torch.optim.SGD(head.parameters(), lr=.1)
        for step in range(3):
            content.zero_grad(set_to_none=True)
            gate_before = head.query_gate.weight.detach().clone()
            output = run(content)
            output['content'].square().mean().backward()
            self.assertGreater(head.output_projection.weight.grad.abs().sum(), 0)
            for module, opens_at in ((head.evidence_norm, 1), (head.input_projection, 1),
                                     (head.query_gate, 1), (head.query_norm, 2)):
                for parameter in module.parameters():
                    self.assertIsNotNone(parameter.grad)
                    if step >= opens_at:
                        self.assertGreater(parameter.grad.abs().sum(), 0)
                    else:
                        self.assertEqual(parameter.grad.count_nonzero(), 0)
            for name, parameter in content.named_parameters():
                if not name.startswith('content_head.'):
                    self.assertIsNone(parameter.grad)
            for value in inputs[:4]:
                self.assertIsNone(value.grad)
            for module in inputs[4:]:
                self.assertTrue(all(parameter.grad is None for parameter in module.parameters()))
            optimizer.step()
            self.assertEqual(torch.equal(gate_before, head.query_gate.weight), step == 0)

    def test_full_pool_losses_do_not_train_content_head(self):
        _, content, run, _ = conditioned_case()
        output = run(content)
        (output['enc_logits'].square().mean() + output['enc_boxes'].square().mean()).backward()
        self.assertTrue(all(parameter.grad is None for parameter in content.content_head.parameters()))
        self.assertGreater(content.projection.weight.grad.abs().sum(), 0)

    def _check_real_decoder(self, loss_kind):
        self.assertIn('content_query_conditioned', inspect.signature(DFINEBoundaryScore).parameters)
        torch.manual_seed(27)
        model = DFINEBoundaryScore(nn.Identity(), FeatureEncoder(), tiny_decoder(), hidden_dim=8,
                                   query_pool_size=360, query_evidence_dim=8, checkpoint_strips=False,
                                   use_query_content=True, content_query_conditioned=True).train()
        with torch.no_grad():
            model.frontend.delta_projection.weight.normal_(std=.2)
            model.decoder.pre_bbox_head.layers[-1].weight.normal_(std=.03)
            for head in model.decoder.dec_bbox_head:
                head.layers[-1].weight.normal_(std=.03)
        feature = torch.randn(1, 16, 20, 20)
        targets = [{'labels': torch.tensor([1]), 'boxes': torch.tensor([[.5, .5, .2, .2]])}]
        model.frontend.content_enabled = False
        rng = torch.get_rng_state()
        with torch.no_grad():
            baseline = model(feature, targets)
        model.frontend.content_enabled = True
        torch.set_rng_state(rng)
        output = model(feature, targets)
        for actual, reference in ((output, baseline), (output['dn_pre_outputs'], baseline['dn_pre_outputs'])):
            for key in ('pred_logits', 'pred_boxes'):
                torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)
        self.assertEqual(output['pred_boxes'].shape, (1, 300, 4))
        self.assertEqual(output['enc_aux_outputs'][0]['pred_logits'].shape, (1, 360, 4))
        key = 'pred_logits' if loss_kind == 'classification' else 'pred_boxes'
        output[key].square().mean().backward()
        self.assertGreater(model.frontend.content_head.output_projection.weight.grad.abs().sum(), 0)
        self.assertTrue(all(parameter.grad is None for name, parameter in model.frontend.named_parameters()
                            if not name.startswith('content_head.')))

    def test_real_decoder_classification_gradient(self):
        self._check_real_decoder('classification')

    def test_real_decoder_localization_gradient(self):
        self._check_real_decoder('localization')
