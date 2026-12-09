"""CPU autograd checks for the temporary G5 training cache."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_g5_cache_diagnostic import SixHeads, setup_model
from src.zoo.dfine.all_layer_strip import LayerStripHeads
from tools.g5_cache_diagnostic import G5CacheDiagnostic


def freeze_unused_encoders(model):
    for head in model.refiner.heads[1:]:
        for name in ("projection", "strip_encoder", "edge_fusion"):
            getattr(head, name).requires_grad_(False)


def loss_from(outputs):
    return sum(value["calibrated_corners"].square().mean() for value in outputs)


class DenoisingSixHeads(SixHeads):
    """Use the frozen LayerStripHeads slicing path with two DN queries."""

    def __init__(self):
        super().__init__()
        heads = self.refiner.heads
        self.refiner = LayerStripHeads(
            6, in_channels=4, query_dim=4, hidden_dim=64, num_points=3,
            query_chunk_size=2, query_fusion="channel_gate",
        )
        self.refiner.heads = heads
        self.checkpoint_strips = False

    def forward(self, feature, queries, boxes, corners):
        return [self.refiner(index, feature, queries, boxes, (64, 64), {
            "pred_corners": corners + index * 0.1, "ref_points": boxes,
            "up": feature.new_tensor([0.5]), "reg_scale": feature.new_tensor([4.0]),
            "num_denoising": 2,
        }, self.checkpoint_strips) for index in range(6)]


class G5CacheTrainingTests(unittest.TestCase):
    def test_encoding_checkpoint_preserves_outputs_and_all_gradients(self):
        for mode in G5CacheDiagnostic.MODES:
            with self.subTest(mode=mode), setup_model() as (initial, inputs):
                runs = []
                for checkpoint_encoding in (False, True):
                    model = deepcopy(initial).train()
                    model.checkpoint_strips = False
                    if mode == "shared_evidence":
                        freeze_unused_encoders(model)
                    feature, query, boxes = (value.clone() for value in inputs)
                    feature.requires_grad_(True)
                    query.requires_grad_(True)
                    encoder_calls = []
                    handle = model.refiner.heads[0].strip_encoder.register_forward_pre_hook(
                        lambda *_args: encoder_calls.append(1)
                    )
                    with G5CacheDiagnostic(model, mode, checkpoint_encoding=checkpoint_encoding) as diagnostic:
                        outputs = model(feature, query, boxes)
                        forward_calls = len(encoder_calls)
                        report = diagnostic.report()
                        self.assertIsNone(diagnostic._evidence)
                        loss_from(outputs).backward()
                        self.assertEqual(diagnostic.report(), report)
                    handle.remove()
                    self.assertEqual(len(encoder_calls) > forward_calls, checkpoint_encoding)
                    gradients = {name: None if p.grad is None else p.grad.clone()
                                 for name, p in model.named_parameters()}
                    runs.append((outputs, gradients, feature.grad, query.grad))
                for expected, actual in zip(runs[0][0], runs[1][0]):
                    for key in expected:
                        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
                for name, expected in runs[0][1].items():
                    actual = runs[1][1][name]
                    if expected is None:
                        self.assertIsNone(actual, name)
                    else:
                        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7, msg=name)
                for expected, actual in zip(runs[0][2:], runs[1][2:]):
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)

    def test_later_loss_trains_first_encoder_and_skips_frozen_encoders(self):
        for checkpoint_encoding in (False, True):
            with self.subTest(checkpoint_encoding=checkpoint_encoding), setup_model() as (model, inputs):
                model.train()
                model.checkpoint_strips = False
                freeze_unused_encoders(model)
                with G5CacheDiagnostic(model, "shared_evidence", checkpoint_encoding=checkpoint_encoding):
                    outputs = model(*inputs)
                # Backward also works after hook restoration and cache cleanup.
                outputs[-1]["calibrated_corners"].square().mean().backward()
                for name in ("projection", "strip_encoder", "edge_fusion"):
                    parameters = list(getattr(model.refiner.heads[0], name).parameters())
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters))
                    self.assertGreater(sum(p.grad.abs().sum().item() for p in parameters), 0, name)
                    for head in model.refiner.heads[1:]:
                        for parameter in getattr(head, name).parameters():
                            self.assertFalse(parameter.requires_grad)
                            self.assertIsNone(parameter.grad)

    def test_two_batches_backward_match_fresh_context(self):
        with setup_model() as (model, inputs):
            model.train()
            model.checkpoint_strips = False
            freeze_unused_encoders(model)
            reference = deepcopy(model)
            second = tuple(value.repeat(2, *([1] * (value.ndim - 1))) for value in inputs)
            second = (second[0] + 1.5, second[1] - 0.2, second[2])
            with G5CacheDiagnostic(model, "shared_evidence", checkpoint_encoding=True) as diagnostic:
                loss_from(model(*inputs)).backward()
                model.zero_grad(set_to_none=True)
                actual = model(*second)
                loss_from(actual).backward()
                self.assertEqual(diagnostic.report()["forwards"], 2)
                self.assertEqual(diagnostic.report()["layers"][0]["encode_calls"], 2)
                self.assertIsNone(diagnostic._evidence)
                self.assertIsNone(diagnostic._grid)
            with G5CacheDiagnostic(reference, "shared_evidence", checkpoint_encoding=True):
                expected = reference(*second)
                loss_from(expected).backward()
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a["calibrated_corners"], b["calibrated_corners"], rtol=0, atol=0)
            for (name, actual), (_, expected) in zip(model.named_parameters(), reference.named_parameters()):
                if expected.grad is None:
                    self.assertIsNone(actual.grad, name)
                else:
                    torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0, msg=name)

    def test_native_layer_strip_heads_preserves_dn_prefix_and_gradient(self):
        with setup_model() as (_, inputs):
            model = DenoisingSixHeads().train()
            freeze_unused_encoders(model)
            feature, queries, boxes = inputs
            queries = torch.cat((queries[:, :2], queries), dim=1)
            boxes = torch.cat((boxes[:, :2], boxes), dim=1)
            corners = torch.randn(1, 5, 132, requires_grad=True)
            with G5CacheDiagnostic(model, "shared_evidence", checkpoint_encoding=True) as diagnostic:
                outputs = model(feature, queries, boxes, corners)
                for index, output in enumerate(outputs):
                    torch.testing.assert_close(output[:, :2], corners[:, :2] + index * 0.1, rtol=0, atol=0)
                outputs[-1][:, :2].sum().backward()
                torch.testing.assert_close(corners.grad[:, :2], torch.ones_like(corners[:, :2]), rtol=0, atol=0)
                torch.testing.assert_close(corners.grad[:, 2:], torch.zeros_like(corners[:, 2:]), rtol=0, atol=0)
                self.assertEqual(diagnostic.report()["layers"][0]["grid_sample_calls"], 2)

    def test_rejects_training_with_whole_head_checkpoint(self):
        with setup_model() as (model, inputs):
            model.train()
            model.checkpoint_strips = True
            with self.assertRaisesRegex(RuntimeError, "checkpoint_strips"):
                with G5CacheDiagnostic(model, "shared_evidence", checkpoint_encoding=True):
                    model(*inputs)
            self.assertNotIn("forward", vars(model))
            self.assertIsNone(G5CacheDiagnostic._owner)


if __name__ == "__main__":
    unittest.main()
