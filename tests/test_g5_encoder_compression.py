"""CPU checks for structured pruning of the first shared G5 encoder."""
from copy import deepcopy
import importlib
from pathlib import Path
import unittest

import torch
from torch import nn

from src.zoo.dfine.strip_probability_head import StripProbabilityHead


ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = ('projection', 'strip_encoder', 'edge_fusion')


def model_fixture():
    model = nn.Module()
    model.refiner = nn.Module()
    model.refiner.heads = nn.ModuleList([
        StripProbabilityHead(256, 256, hidden_dim=64, normal_points=7,
            normal_kernel_size=3, query_fusion='channel_gate', use_log_prior=False)
        for _ in range(6)])
    with torch.no_grad():
        for head in model.refiner.heads:
            head.query_projection.weight.normal_(std=.02)
            head.score_head[-1].weight.normal_(std=.02)
    return model.eval().requires_grad_(False)


class EncoderCompressionTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT / 'tools/g5_encoder_compression.py').is_file(),
                        'Shared G5 encoder compression is not implemented')
        self.Context = importlib.import_module('tools.g5_encoder_compression').G5EncoderCompression
        torch.manual_seed(391)
        self.model = model_fixture()
        self.head = self.model.refiner.heads[0]

    def equal(self, left, right):
        torch.testing.assert_close(left, right, atol=0, rtol=0, equal_nan=True)

    def test_width64_real_head_identity_and_restore(self):
        source = torch.randn(1, 256, 8, 8)
        queries = torch.randn(1, 2, 256)
        boxes = torch.tensor([[[.45, .45, .25, .3], [.7, .6, .15, .2]]])
        distribution = dict(pred_corners=torch.randn(1, 2, 132), ref_points=boxes,
                            up=torch.tensor([.5]), reg_scale=torch.tensor([4.]))
        original_modules = tuple(getattr(self.head, name) for name in COMPONENTS)
        original_state = {name: value.clone() for name, value in self.model.state_dict().items()}
        with torch.inference_mode():
            expected = self.head(source, queries, boxes, (64, 64), distribution)
        with self.Context(self.model, channels=64) as context, torch.inference_mode():
            actual = self.head(source, queries, boxes, (64, 64), distribution)
            self.equal(actual, expected)
            self.assertEqual(context.report()['selected_input'], list(range(64)))
            self.assertEqual(context.report()['selected_output'], list(range(64)))
            self.assertEqual(context.report()['encoder_parameter_reduction'], 0)
        self.assertEqual(tuple(getattr(self.head, name) for name in COMPONENTS), original_modules)
        self.equal(self.model.state_dict(), original_state)

    def test_pruned_weights_layout_and_64_dimensional_output(self):
        for width in (48, 32):
            with self.subTest(width=width):
                original = deepcopy(self.head)
                later_heads = tuple(tuple(head.parameters()) for head in self.model.refiner.heads[1:])
                gates = self.head.query_projection, self.head.score_head
                with self.Context(self.model, channels=width) as context:
                    report = context.report()
                    ins = torch.tensor(report['selected_input'])
                    outs = torch.tensor(report['selected_output'])
                    self.assertEqual(len(ins), width)
                    self.assertEqual(len(outs), width)
                    self.equal(ins, ins.sort().values)
                    self.equal(outs, outs.sort().values)
                    self.equal(self.head.projection.weight, original.projection.weight[ins])
                    self.equal(self.head.projection.bias, original.projection.bias[ins])
                    self.equal(self.head.strip_encoder[0].weight, original.strip_encoder[0].weight[ins])
                    self.equal(self.head.strip_encoder[0].bias, original.strip_encoder[0].bias[ins])
                    self.equal(self.head.strip_encoder[2].weight, original.strip_encoder[2].weight[outs][:, ins])
                    self.equal(self.head.strip_encoder[2].bias, original.strip_encoder[2].bias[outs])
                    columns = torch.cat([r * 64 + outs for r in range(7)])
                    self.equal(self.head.edge_fusion[0].weight, original.edge_fusion[0].weight[:, columns])
                    self.equal(self.head.edge_fusion[0].bias, original.edge_fusion[0].bias)
                    self.assertEqual(self.head.hidden_dim, 64)
                    self.assertEqual(self.head.strip_encoder[0].groups, width)
                    self.assertEqual(self.head.projection.out_channels, width)
                    self.assertEqual(self.head.strip_encoder[2].in_channels, width)
                    self.assertEqual(self.head.strip_encoder[2].out_channels, width)
                    self.assertEqual(self.head.edge_fusion[0].in_features, 7 * width)
                    self.assertEqual(self.head.edge_fusion[0].out_features, 64)
                    self.assertEqual((self.head.query_projection, self.head.score_head), gates)
                    self.assertEqual(tuple(tuple(head.parameters()) for head in self.model.refiner.heads[1:]), later_heads)
                    with torch.inference_mode():
                        value = self.head.strip_encoder(self.head.projection(torch.randn(2, 256, 5, 7)))
                        self.assertEqual(value.shape, (2, width, 5, 7))
                        value = self.head.edge_fusion(value.mean(2).transpose(1, 2).reshape(2, 7 * width))
                    self.assertEqual(value.shape, (2, 64))
                    self.assertTrue(torch.isfinite(value).all())
                    before = sum(p.numel() for n in COMPONENTS for p in getattr(original, n).parameters())
                    after = sum(p.numel() for n in COMPONENTS for p in getattr(self.head, n).parameters())
                    self.assertEqual(report['encoder_parameter_count_before'], before)
                    self.assertEqual(report['encoder_parameter_count_after'], after)
                    self.assertEqual(report['encoder_parameter_reduction'], before - after)
                    self.assertTrue(all(not p.requires_grad and p.dtype == torch.float32 for p in self.head.parameters()))

    def test_weight_only_ranking_selects_independent_channel_sets(self):
        with torch.no_grad():
            self.head.projection.weight.copy_(torch.arange(1, 65).float()[:, None, None, None])
            self.head.strip_encoder[0].weight.fill_(1)
            self.head.strip_encoder[2].weight.fill_(1)
            self.head.edge_fusion[0].weight.copy_(torch.arange(64, 0, -1).float().repeat(7)[None])
        with self.Context(self.model, channels=32) as context:
            self.assertEqual(context.report()['selected_input'], list(range(32, 64)))
            self.assertEqual(context.report()['selected_output'], list(range(32)))

    def test_exception_restores_original_modules_and_parameters(self):
        originals = tuple(getattr(self.head, name) for name in COMPONENTS)
        parameters = tuple(self.model.parameters())
        context = self.Context(self.model, channels=32)
        with self.assertRaisesRegex(RuntimeError, 'body failure'):
            with torch.inference_mode(), context:
                self.assertTrue(all(not p.is_inference() for p in self.head.projection.parameters()))
                raise RuntimeError('body failure')
        self.assertEqual(tuple(getattr(self.head, name) for name in COMPONENTS), originals)
        self.assertEqual(tuple(self.model.parameters()), parameters)
        with context:
            self.assertEqual(context.report()['channels'], 32)

    def test_invalid_width_training_trainable_and_dtype_rejected_without_mutation(self):
        originals = tuple(getattr(self.head, name) for name in COMPONENTS)
        for width in (0, 16, 65, True):
            with self.subTest(width=width), self.assertRaises(ValueError):
                with self.Context(self.model, channels=width):
                    pass
        for mode in ('train', 'requires_grad', 'dtype'):
            with self.subTest(mode=mode):
                self.model.eval().float().requires_grad_(False)
                if mode == 'train':
                    self.head.train()
                elif mode == 'requires_grad':
                    self.head.projection.weight.requires_grad_(True)
                else:
                    self.head.double()
                with self.assertRaises(ValueError):
                    with self.Context(self.model, channels=32):
                        pass
                self.assertEqual(tuple(getattr(self.head, name) for name in COMPONENTS), originals)


if __name__ == '__main__':
    unittest.main()
