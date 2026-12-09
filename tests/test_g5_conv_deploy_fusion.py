"""CPU equivalence and restoration checks for encoder-only deployment fusion."""

import importlib
from pathlib import Path
import unittest

import torch
from torch import nn

from src.zoo.dfine.hybrid_encoder import ConvNormLayer_fuse, VGGBlock


ROOT = Path(__file__).resolve().parents[1]


class Detector(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = nn.Linear(2, 2)

    def forward(self, images):
        return self.encoder(images)


def prepare(encoder, dtype=torch.float32):
    model = Detector(encoder).to(dtype=dtype).eval().requires_grad_(False)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.running_mean.uniform_(-0.8, 0.8)
                module.running_var.uniform_(0.2, 2.0)
                module.weight.uniform_(-1.3, 1.3)
                module.bias.uniform_(-0.4, 0.4)
    return model


class ConvDeployFusionTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT / 'tools/g5_conv_deploy_fusion.py').is_file(),
                        'Encoder-only deploy fusion is not implemented')
        self.Fusion = importlib.import_module('tools.g5_conv_deploy_fusion').G5ConvDeployFusion
        torch.manual_seed(193)

    def test_nondefault_bn_group_stride_dtype_and_restoration(self):
        model = prepare(nn.Sequential(
            ConvNormLayer_fuse(4, 4, 3, 2, g=4, act='relu'),
            VGGBlock(4, 4, act=nn.ReLU()),
            ConvNormLayer_fuse(4, 6, 1, 1, g=2),
        ), torch.float64)
        originals = tuple(model.encoder)
        decoder, decoder_parameters = model.decoder, tuple(model.decoder.parameters())
        tensors = {key: value.clone() for key, value in model.state_dict().items()}
        images = torch.randn(2, 4, 15, 19, dtype=torch.float64)
        with torch.inference_mode():
            expected = model(images)
        with self.Fusion(model) as fusion:
            self.assertIs(model.decoder, decoder)
            self.assertEqual(tuple(model.decoder.parameters()), decoder_parameters)
            self.assertFalse(hasattr(model.decoder, 'project'))
            self.assertTrue(hasattr(model.encoder[0], 'conv_bn_fused'))
            self.assertTrue(hasattr(model.encoder[1], 'conv'))
            self.assertFalse(hasattr(model.encoder[1], 'conv1'))
            self.assertTrue(all(not module.training for module in model.encoder.modules()))
            self.assertTrue(all(not p.requires_grad and p.dtype == torch.float64
                                and p.device.type == 'cpu' for p in model.encoder.parameters()))
            with torch.inference_mode():
                actual = model(images)
            torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)
            self.assertEqual(fusion.report()['converted_count'], 3)
            self.assertEqual([row['name'] for row in fusion.report()['modules']],
                             ['encoder.0', 'encoder.1', 'encoder.2'])
        self.assertEqual(tuple(model.encoder), originals)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, tensors[key], rtol=0, atol=0)

    def test_float32_branch_fusion_and_exception_restore(self):
        model = prepare(nn.Sequential(VGGBlock(4, 4, act=nn.ReLU())))
        original = model.encoder[0]
        images = torch.randn(2, 4, 17, 13)
        with torch.inference_mode():
            expected = model(images)
        fusion = self.Fusion(model)
        with self.assertRaisesRegex(RuntimeError, 'body failed'):
            with fusion, torch.inference_mode():
                torch.testing.assert_close(model(images), expected, rtol=2e-5, atol=2e-6)
                raise RuntimeError('body failed')
        self.assertIs(model.encoder[0], original)
        self.assertEqual(fusion.report()['converted_count'], 1)

    def test_reject_training_or_trainable_parameters_without_changes(self):
        model = prepare(nn.Sequential(VGGBlock(4, 4, act=nn.ReLU())))
        original = model.encoder[0]
        for change in ('training', 'requires_grad'):
            with self.subTest(change=change):
                model.eval().requires_grad_(False)
                if change == 'training':
                    model.encoder[0].train()
                else:
                    next(model.parameters()).requires_grad_(True)
                with self.assertRaises(ValueError):
                    with self.Fusion(model):
                        pass
                self.assertIs(model.encoder[0], original)

    def test_unsupported_bias_restores_earlier_replacements(self):
        model = prepare(nn.Sequential(VGGBlock(4, 4, act=nn.ReLU()),
                                      ConvNormLayer_fuse(4, 4, 1, 1, bias=True)))
        originals = tuple(model.encoder)
        with self.assertRaisesRegex(ValueError, 'bias'):
            with self.Fusion(model):
                pass
        self.assertEqual(tuple(model.encoder), originals)

    def test_reentry_and_already_deployed_modules_are_not_converted_twice(self):
        deployed = ConvNormLayer_fuse(4, 4, 1, 1).eval()
        deployed.convert_to_deploy()
        model = prepare(nn.Sequential(deployed, VGGBlock(4, 4, act=nn.ReLU())))
        original = model.encoder[1]
        fusion = self.Fusion(model)
        for _ in range(2):
            with fusion:
                self.assertIs(model.encoder[0], deployed)
                self.assertEqual(fusion.report()['converted_count'], 1)
                with self.assertRaisesRegex(RuntimeError, 'active'):
                    fusion.__enter__()
            self.assertIs(model.encoder[1], original)


if __name__ == '__main__':
    unittest.main()
