"""The projection is training-only and the final reference has no gradient path."""

import copy
import importlib
import importlib.util
import unittest

import torch
from torch import nn

from tools.query_instance_features import instance_feature_loss


class DummyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Linear(256, 3)

    def forward(self, queries):
        return self.decoder(queries)


class InstanceProjectionTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec('tools.query_instance_projection'),
            'training-only instance projection is missing',
        )
        self.helper = importlib.import_module('tools.query_instance_projection')

    def test_architecture_and_checkpoint_have_exactly_41152_parameters(self):
        head = self.helper.InstanceProjection()
        self.assertEqual(sum(parameter.numel() for parameter in head.parameters()), 41152)
        expected = {'fc1.weight': (128, 256), 'fc1.bias': (128,),
                    'fc2.weight': (64, 128), 'fc2.bias': (64,)}
        self.assertEqual({key: tuple(value.shape) for key, value in head.state_dict().items()},
                         expected)
        self.assertEqual(self.helper.PROJECTION_PREFIX, 'instance_projection.')
        self.assertEqual(self.helper.PROJECTION_SHAPES,
                         {'instance_projection.' + key: shape for key, shape in expected.items()})
        self.assertEqual(head.norm.normalized_shape, (256,))
        self.assertFalse(head.norm.elementwise_affine)
        self.assertIsInstance(head.act, nn.GELU)
        inputs = torch.randn(1, 4, 256)
        expected_output = head.fc2(head.act(head.fc1(head.norm(inputs))))
        torch.testing.assert_close(head(inputs), expected_output)

    def test_install_preserves_detector_forward_and_export_strictly_reloads(self):
        model = DummyDetector().eval()
        inputs = torch.randn(1, 4, 256)
        original_forward = model.forward.__func__
        original_state = copy.deepcopy(model.state_dict())
        original_output = model(inputs)
        head = self.helper.install_projection(model)
        self.assertIs(head, model.instance_projection)
        self.assertIs(model.forward.__func__, original_forward)
        self.assertTrue(all(not module._forward_hooks and not module._forward_pre_hooks
                            for module in model.modules()))
        calls = []
        handle = head.register_forward_hook(lambda *args: calls.append(True))
        try:
            torch.testing.assert_close(model(inputs), original_output, rtol=0, atol=0)
        finally:
            handle.remove()
        self.assertEqual(calls, [])
        state = model.state_dict()
        self.assertEqual(set(state) - set(original_state), set(self.helper.PROJECTION_SHAPES))
        exported = self.helper.detector_state(state)
        self.assertEqual(set(exported), set(original_state))
        for key in original_state:
            torch.testing.assert_close(exported[key], original_state[key], rtol=0, atol=0)
        restored = DummyDetector().eval()
        restored.load_state_dict(exported, strict=True)
        torch.testing.assert_close(restored(inputs), original_output, rtol=0, atol=0)
        sentinel = torch.ones(1)
        similar = {'instance_projection_extra.weight': sentinel,
                   'decoder.instance_projection.weight': sentinel,
                   'instance_projection.fc1.weight': sentinel}
        self.assertEqual(set(self.helper.detector_state(similar)),
                         {'instance_projection_extra.weight', 'decoder.instance_projection.weight'})
        self.assertEqual(len(similar), 3)

    def test_loss_trains_early_and_head_but_detaches_reference_and_preserves_inputs(self):
        head = self.helper.install_projection(DummyDetector())
        early = torch.randn(1, 2, 256, requires_grad=True)
        late = torch.randn(1, 2, 256, requires_grad=True)
        before = early.detach().clone(), late.detach().clone()
        projected_early, projected_late = self.helper.project_features(head, early, late)
        self.assertEqual(projected_early.shape, (1, 2, 64))
        self.assertTrue(projected_early.requires_grad)
        self.assertFalse(projected_late.requires_grad)
        self.assertIsNone(projected_late.grad_fn)
        boxes = torch.tensor([[.2, .5, .2, .2], [.6, .5, .2, .2]])
        targets = [{'boxes': boxes, 'labels': torch.tensor([0, 0])}]
        predictions = {'pred_boxes': boxes[None],
                       'pred_logits': torch.tensor([[[3., -3.], [3., -3.]]])}
        indices = [(torch.arange(2), torch.arange(2))]
        loss, count, _ = instance_feature_loss(
            projected_early, projected_late, predictions, predictions,
            targets, indices, indices)
        self.assertEqual(count.item(), 2)
        loss.backward()
        self.assertGreater(early.grad.abs().sum().item(), 0)
        self.assertIsNone(late.grad)
        for parameter in head.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        torch.testing.assert_close(early.detach(), before[0], rtol=0, atol=0)
        torch.testing.assert_close(late.detach(), before[1], rtol=0, atol=0)

    def test_install_preserves_rng_and_uses_reproducible_standard_initialization(self):
        model = DummyDetector()
        before = torch.get_rng_state().clone()
        head = self.helper.install_projection(model)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        torch.rand(17)
        second_model = DummyDetector()
        second_before = torch.get_rng_state().clone()
        second = self.helper.install_projection(second_model)
        self.assertTrue(torch.equal(torch.get_rng_state(), second_before))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            expected = self.helper.InstanceProjection()
        for key, value in head.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[key], rtol=0, atol=0)
            torch.testing.assert_close(value, expected.state_dict()[key], rtol=0, atol=0)

    def test_cpu_bfloat16_autocast_keeps_projection_float32(self):
        head = self.helper.install_projection(DummyDetector())
        early = torch.randn(1, 2, 256, dtype=torch.bfloat16, requires_grad=True)
        late = torch.randn_like(early, requires_grad=True)
        with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
            projected_early, projected_late = self.helper.project_features(head, early, late)
        self.assertEqual(projected_early.dtype, torch.float32)
        self.assertEqual(projected_late.dtype, torch.float32)
        torch.testing.assert_close(projected_early, head(early.float()))
        torch.testing.assert_close(projected_late, head(late.float()).detach())
        projected_early.square().mean().backward()
        self.assertTrue(torch.isfinite(early.grad).all())
        self.assertIsNone(late.grad)

    def test_deepcopy_has_independent_projection_parameters(self):
        model = DummyDetector()
        head = self.helper.install_projection(model)
        copied = copy.deepcopy(model)
        for source, target in zip(head.parameters(), copied.instance_projection.parameters()):
            self.assertNotEqual(source.data_ptr(), target.data_ptr())
            torch.testing.assert_close(source, target, rtol=0, atol=0)
        with torch.no_grad():
            copied.instance_projection.fc1.weight.add_(1)
        self.assertFalse(torch.equal(head.fc1.weight, copied.instance_projection.fc1.weight))


if __name__ == '__main__':
    unittest.main()
