"""CPU equivalence and restoration for HGNetv2 backbone Conv/BN fusion."""

import importlib
from pathlib import Path
import unittest

import torch
from torch import nn

from src.nn.backbone.common import FrozenBatchNorm2d
from src.nn.backbone.hgnetv2 import ConvBNAct


class Detector(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.encoder = ConvBNAct(4, 4, 1, use_lab=True)
        self.refiner = nn.Linear(4, 4)

    def forward(self, images):
        return self.backbone(images)


def prepare(backbone):
    model = Detector(backbone).eval().requires_grad_(False)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (nn.BatchNorm2d, FrozenBatchNorm2d)):
                module.running_mean.uniform_(-0.7, 0.7)
                module.running_var.uniform_(0.2, 1.8)
                if module.weight is not None:
                    module.weight.uniform_(-1.2, 1.2)
                    module.bias.uniform_(-0.4, 0.4)
            if isinstance(module, ConvBNAct) and module.use_lab and module.use_act:
                module.lab.scale.fill_(1.7)
                module.lab.bias.fill_(-0.2)
    return model


class BackboneDeployFusionTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / 'tools/g5_backbone_deploy_fusion.py'
        self.assertTrue(path.is_file(), 'Backbone deploy fusion context is missing')
        self.Fusion = importlib.import_module('tools.g5_backbone_deploy_fusion').G5BackboneDeployFusion
        torch.manual_seed(419)

    def test_frozen_and_standard_bn_with_padding_groups_lab_and_restoration(self):
        first = ConvBNAct(4, 4, 3, stride=2, groups=4, use_lab=True)
        first.bn = FrozenBatchNorm2d(4, eps=0.003)
        second = ConvBNAct(4, 6, 2, groups=2, padding='same', use_lab=True)
        second.bn.eps = 0.002
        third = ConvBNAct(6, 6, 1, use_act=False)
        third.conv.bias = nn.Parameter(torch.randn(6))
        model = prepare(nn.Sequential(first, second, third))
        originals = [(block, block.conv, block.bn, block.act, block.lab) for block in model.backbone]
        pad, terminal = second.conv[0], second.conv[1]
        outside = (model.encoder.conv, model.encoder.bn, model.refiner.weight)
        snapshot = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        images = torch.randn(2, 4, 15, 19)
        with torch.inference_mode():
            expected = model(images)
            with self.Fusion(model) as fusion:
                actual = model(images)
                torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)
                self.assertEqual(fusion.report()['converted_count'], 3)
                self.assertEqual([row['name'] for row in fusion.report()['modules']],
                                 ['backbone.0', 'backbone.1', 'backbone.2'])
                for block, _conv, _bn, act, lab in originals:
                    self.assertIsInstance(block.bn, nn.Identity)
                    self.assertIs(block.act, act)
                    self.assertIs(block.lab, lab)
                    conv = block.conv[-1] if isinstance(block.conv, nn.Sequential) else block.conv
                    self.assertFalse(conv.weight.requires_grad)
                    self.assertGreaterEqual(conv.weight._version, 0)
                    self.assertEqual(conv.weight.dtype, torch.float32)
                self.assertIs(second.conv[0], pad)
                self.assertIsNot(second.conv[1], terminal)
                self.assertEqual(first.conv.groups, 4)
                self.assertEqual(second.conv[1].groups, 2)
                self.assertIs(model.encoder.conv, outside[0])
                self.assertIs(model.encoder.bn, outside[1])
                self.assertIs(model.refiner.weight, outside[2])
        for block, conv, bn, act, lab in originals:
            self.assertIs(block.conv, conv)
            self.assertIs(block.bn, bn)
            self.assertIs(block.act, act)
            self.assertIs(block.lab, lab)
        self.assertIs(second.conv[1], terminal)
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, snapshot[name], rtol=0, atol=0)

    def test_nonaffine_bn_is_supported(self):
        block = ConvBNAct(4, 4, 3, groups=2)
        block.bn = nn.BatchNorm2d(4, affine=False, eps=0.02)
        model = prepare(block)
        images = torch.randn(1, 4, 7, 9)
        with torch.no_grad():
            expected = model(images)
            with self.Fusion(model) as fusion:
                torch.testing.assert_close(model(images), expected, rtol=2e-5, atol=2e-6)
                self.assertEqual(fusion.report()['converted_count'], 1)

    def test_body_exception_and_partial_entry_restore_original_objects(self):
        model = prepare(nn.Sequential(ConvBNAct(4, 4, 3), ConvBNAct(4, 4, 1)))
        originals = [(block.conv, block.bn) for block in model.backbone]
        with self.assertRaisesRegex(RuntimeError, 'body failed'):
            with self.Fusion(model):
                raise RuntimeError('body failed')
        self.assertEqual([(block.conv, block.bn) for block in model.backbone], originals)
        model.backbone[1].bn = nn.BatchNorm2d(4, track_running_stats=False).eval().requires_grad_(False)
        invalid_bn = model.backbone[1].bn
        with self.assertRaisesRegex(ValueError, 'running'):
            with self.Fusion(model):
                pass
        self.assertIs(model.backbone[0].conv, originals[0][0])
        self.assertIs(model.backbone[0].bn, originals[0][1])
        self.assertIs(model.backbone[1].bn, invalid_bn)

    def test_identity_bn_and_nested_context_do_not_convert_twice(self):
        model = prepare(nn.Sequential(ConvBNAct(4, 4, 1), ConvBNAct(4, 4, 3)))
        model.backbone[0].bn = nn.Identity().eval()
        unchanged = model.backbone[0].conv
        original = model.backbone[1].conv
        fusion = self.Fusion(model)
        for _ in range(2):
            with fusion:
                self.assertEqual(fusion.report()['converted_count'], 1)
                self.assertIs(model.backbone[0].conv, unchanged)
                active = model.backbone[1].conv
                with self.Fusion(model) as nested:
                    self.assertEqual(nested.report()['converted_count'], 0)
                    self.assertIs(model.backbone[1].conv, active)
                with self.assertRaisesRegex(RuntimeError, 'active'):
                    fusion.__enter__()
            self.assertIs(model.backbone[1].conv, original)

    def test_rejects_training_trainable_and_non_fp32_before_changes(self):
        model = prepare(nn.Sequential(ConvBNAct(4, 4, 1)))
        original = model.backbone[0].conv
        for problem in ('eval', 'frozen', 'FP32'):
            with self.subTest(problem=problem):
                model.float().eval().requires_grad_(False)
                if problem == 'eval':
                    model.backbone.train()
                elif problem == 'frozen':
                    next(model.parameters()).requires_grad_(True)
                else:
                    model.backbone.half()
                with self.assertRaisesRegex(ValueError, problem):
                    with self.Fusion(model):
                        pass
                self.assertIs(model.backbone[0].conv, original)


if __name__ == '__main__':
    unittest.main()
