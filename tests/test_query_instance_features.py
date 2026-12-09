"""Instance supervision follows ground-truth identity and stops teacher gradients."""

import importlib
import importlib.util
import unittest

import torch
from torch import nn


class InstanceFeatureTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec('tools.query_instance_features'),
            'instance feature helper is missing',
        )
        self.helper = importlib.import_module('tools.query_instance_features')

    def fixture(self, labels=(0, 0), batch=1):
        boxes = torch.tensor([[.2 + .15 * i, .5, .2, .2]
                              for i in range(len(labels))])
        targets = [{'boxes': boxes.clone(), 'labels': torch.tensor(labels)}
                   for _ in range(batch)]
        logits = torch.full((batch, len(labels), 2), -3.)
        for i, label in enumerate(labels):
            logits[:, i, label] = 3.
        predictions = {'pred_boxes': boxes.repeat(batch, 1, 1),
                       'pred_logits': logits}
        indices = [(torch.arange(len(labels)), torch.arange(len(labels)))
                   for _ in range(batch)]
        return targets, predictions, indices

    def test_matches_ground_truth_identity_across_reordered_query_slots(self):
        targets, early_predictions, early_indices = self.fixture(labels=(0, 1))
        final_predictions = {name: value.flip(1)
                             for name, value in early_predictions.items()}
        early = torch.tensor([[[1., -1., 0.], [0., 1., -1.]]],
                             requires_grad=True)
        late = early.detach().flip(1).clone().requires_grad_()
        final_indices = [(torch.tensor([0, 1]), torch.tensor([1, 0]))]
        loss, count, stats = self.helper.instance_feature_loss(
            early, late, early_predictions, final_predictions, targets,
            early_indices, final_indices)
        torch.testing.assert_close(loss, torch.tensor(0.), atol=1e-6, rtol=0)
        self.assertEqual(count, 2)
        self.assertEqual(stats['different_slot_count'], 2)
        self.assertEqual(stats['anchors_with_negatives'], 0)
        self.assertEqual(stats['contrast_sum'], 0)

    def test_only_same_image_same_class_reliable_other_instances_are_negatives(self):
        targets, predictions, indices = self.fixture(labels=(0, 0, 1), batch=2)
        early = torch.tensor([[[1., -1., 0.], [0., 1., -1.], [1., -1., 0.]],
                              [[1., -1., 0.], [0., 1., -1.], [1., -1., 0.]]],
                             requires_grad=True)
        late = early.detach().clone()
        loss, count, stats = self.helper.instance_feature_loss(
            early, late, predictions, predictions, targets, indices, indices)
        # Positive cosine = 1; the only same-class negative has cosine = -.5.
        expected_ce = torch.logaddexp(torch.tensor(0.), torch.tensor(-15.))
        torch.testing.assert_close(loss, expected_ce * 4, atol=1e-6, rtol=0)
        self.assertEqual(count, 6)
        self.assertEqual(stats['anchors_with_negatives'], 4)
        torch.testing.assert_close(stats['hardest_negative_cosine_sum'],
                                   torch.tensor(-2.), atol=1e-6, rtol=0)
        torch.testing.assert_close(stats['margin_sum'], torch.tensor(6.),
                                   atol=1e-6, rtol=0)

    def test_identical_same_class_instances_have_log_two_contrast(self):
        targets, predictions, indices = self.fixture()
        early = torch.tensor([[[1., -1., 0.], [1., -1., 0.]]],
                             requires_grad=True)
        loss, count, stats = self.helper.instance_feature_loss(
            early, early.detach(), predictions, predictions, targets,
            indices, indices)
        torch.testing.assert_close(loss, torch.log(torch.tensor(2.)) * 2)
        self.assertEqual(count, 2)
        torch.testing.assert_close(stats['contrast_sum'], loss.detach())

    def test_masks_wrong_class_low_iou_and_worse_final_predictions(self):
        targets, early_predictions, indices = self.fixture(labels=(0, 0, 0, 0, 0))
        final_predictions = {name: value.clone()
                             for name, value in early_predictions.items()}
        final_predictions['pred_logits'][0, 0] = torch.tensor([-3., 3.])
        final_predictions['pred_boxes'][0, 1, 0] += .2  # IoU = 0.
        final_predictions['pred_boxes'][0, 2, 0] += .05  # IoU = .6 < early 1.
        early_predictions['pred_boxes'][0, 3, 0] += .15  # Early IoU < .3.
        early = torch.randn(1, 5, 4, requires_grad=True)
        loss, count, stats = self.helper.instance_feature_loss(
            early, torch.randn_like(early), early_predictions, final_predictions,
            targets, indices, indices)
        self.assertEqual(count, 1)
        self.assertEqual(stats['teacher_key_count'], 3)
        self.assertEqual(stats['anchors_with_negatives'], 1)
        torch.testing.assert_close(stats['early_iou_sum'], torch.tensor(1.))
        torch.testing.assert_close(stats['final_iou_sum'], torch.tensor(1.))
        loss.backward()
        self.assertTrue(torch.equal(early.grad[0, :4], torch.zeros(4, 4)))
        self.assertGreater(early.grad[0, 4].abs().sum(), 0)

    def test_only_early_features_receive_gradients_and_inputs_are_unchanged(self):
        targets, predictions, indices = self.fixture()
        early_predictions = {name: value.clone().requires_grad_()
                             for name, value in predictions.items()}
        final_predictions = {name: value.clone().requires_grad_()
                             for name, value in predictions.items()}
        early = torch.tensor([[[2., -1., 0.], [1., 3., -2.]]], requires_grad=True)
        late = torch.tensor([[[1., 0., -1.], [-1., 1., 0.]]], requires_grad=True)
        before = (early.detach().clone(), late.detach().clone())
        loss, count, stats = self.helper.instance_feature_loss(
            early, late, early_predictions, final_predictions, targets,
            indices, indices)
        loss.backward()
        self.assertGreater(early.grad.abs().sum(), 0)
        self.assertIsNone(late.grad)
        for predictions in (early_predictions, final_predictions):
            self.assertTrue(all(value.grad is None for value in predictions.values()))
        self.assertTrue(torch.equal(early.detach(), before[0]))
        self.assertTrue(torch.equal(late.detach(), before[1]))
        self.assertFalse(count.requires_grad)
        self.assertEqual(count.ndim, 0)
        self.assertTrue(all(value.ndim == 0 and not value.requires_grad
                            for value in stats.values()))

    def test_constant_features_and_empty_matches_have_finite_gradients(self):
        targets, predictions, indices = self.fixture(labels=(0,))
        early = torch.ones(1, 1, 3, requires_grad=True)
        loss, count, _ = self.helper.instance_feature_loss(
            early, torch.ones_like(early), predictions, predictions, targets,
            indices, indices)
        self.assertEqual(count, 1)
        self.assertEqual(loss, 1)
        loss.backward()
        self.assertTrue(torch.isfinite(early.grad).all())
        early = torch.randn(1, 1, 3, requires_grad=True)
        empty = [(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))]
        loss, count, stats = self.helper.instance_feature_loss(
            early, early.detach(), predictions, predictions, targets, empty, empty)
        self.assertEqual(loss, 0)
        self.assertEqual(count, 0)
        self.assertTrue(all(value == 0 for value in stats.values()))
        loss.backward()
        self.assertTrue(torch.equal(early.grad, torch.zeros_like(early)))

    def test_capture_excludes_denoising_keeps_live_early_and_cleans_hooks(self):
        model = nn.Module()
        model.decoder = nn.Module()
        model.decoder.decoder = nn.Module()
        layers = nn.ModuleList([nn.Identity(), nn.Identity()])
        model.decoder.decoder.layers = layers
        source = torch.randn(1, 305, 4, requires_grad=True)
        capture = self.helper.InstanceFeatureCapture()
        with capture.attached(model):
            layers[0](source * 2)
            layers[-1](source * 3)
        self.assertEqual(capture.early.shape, (1, 300, 4))
        torch.testing.assert_close(capture.early, source[:, -300:] * 2)
        torch.testing.assert_close(capture.late, source[:, -300:] * 3)
        self.assertTrue(capture.early.requires_grad)
        self.assertFalse(capture.late.requires_grad)
        self.assertTrue(all(not layer._forward_hooks for layer in layers))
        capture.early.sum().backward()
        self.assertTrue(torch.equal(source.grad[:, :5], torch.zeros(1, 5, 4)))
        self.assertTrue(torch.equal(source.grad[:, 5:], torch.full((1, 300, 4), 2.)))
        capture.clear()
        self.assertIsNone(capture.early)
        self.assertIsNone(capture.late)
        with self.assertRaisesRegex(RuntimeError, 'forward failed'):
            with capture.attached(model):
                self.assertIsNone(capture.early)
                self.assertIsNone(capture.late)
                raise RuntimeError('forward failed')
        self.assertTrue(all(not layer._forward_hooks for layer in layers))


if __name__ == '__main__':
    unittest.main()
