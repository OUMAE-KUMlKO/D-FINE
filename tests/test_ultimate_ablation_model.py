import copy
from contextlib import nullcontext
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.boundary_score import DFINEBoundaryScore
from src.zoo.dfine.dfine_decoder import DFINETransformer
from src.zoo.dfine.dfine_criterion import DFINECriterion
from src.zoo.dfine.matcher import HungarianMatcher


class Features(nn.Module):
    def forward(self, images):
        feature = F.avg_pool2d(images, 8).expand(-1, 256, -1, -1)
        return [feature, F.avg_pool2d(feature, 2), F.avg_pool2d(feature, 4)]


def source_model():
    encoder = nn.Identity()
    encoder.hidden_dim = 256
    decoder = DFINETransformer(num_classes=3, feat_channels=[256] * 3,
        num_points=[3, 6, 3], dim_feedforward=128, num_denoising=2)
    return DFINEBoundaryScore(Features(), encoder, decoder, hidden_dim=4,
        num_points=3, query_fusion='channel_gate', first_sampling=True,
        checkpoint_strips=False)


class UltimateAblationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_eight_component_sets_reuse_common_modules_and_copy_q_hooks(self):
        from tools.ultimate_ablation_model import VARIANTS, component_flags, configure_ablation
        self.assertEqual(VARIANTS, ('baseline', 'c', 'q', 'g5', 'cq', 'g5_c', 'g5_q', 'g5_cq'))
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                source = source_model()
                model = configure_ablation(source, variant)
                flags = component_flags(variant)
                self.assertEqual(flags, dict(g5='g5' in variant,
                    c=variant in ('c', 'cq', 'g5_c', 'g5_cq'),
                    q=variant in ('q', 'cq', 'g5_q', 'g5_cq')))
                for name in ('backbone', 'encoder', 'decoder'):
                    self.assertIs(getattr(model, name), getattr(source, name))
                self.assertEqual(model.decoder.num_layers, 6)
                self.assertEqual(model.decoder.num_queries, 300)
                state = model.state_dict()
                for prefix, present in (('refiner.', flags['g5']),
                        ('frontend.', flags['c'] or flags['q']),
                        ('first_sampling_head.', flags['q']), ('boundary_content.', flags['q'])):
                    self.assertEqual(any(key.startswith(prefix) for key in state), present, prefix)
                if flags['g5']:
                    self.assertIs(model.refiner, source.refiner)
                if flags['q']:
                    self.assertIs(model.first_sampling_head, source.first_sampling_head)
                    if not flags['c']:
                        self.assertEqual(set(model.frontend.state_dict()),
                                         {'projection.weight', 'projection.bias'})
                    ema = copy.deepcopy(model)
                    self.assertIs(ema.decoder.decoder.layers[0].cross_attn.ms_deformable_attn_core.__self__,
                                  ema.boundary_content)
                    self.assertIsNot(ema.boundary_content, model.boundary_content)
                elif flags['c']:
                    self.assertFalse(model.frontend.export_boundary_evidence)
                    self.assertFalse(hasattr(model, 'first_sampling_head'))
                    self.assertFalse(hasattr(model, 'boundary_content'))
                if variant == 'g5_cq':
                    self.assertIs(model, source)
        with self.assertRaises(ValueError):
            component_flags('unknown')

    def test_real_forward_criterion_detach_and_zero_q_predictions(self):
        from tools.ultimate_ablation_model import VARIANTS, component_flags, configure_ablation
        from tools.train_g5_wide_evidence_full120 import wide_training_context
        source = source_model()
        images = torch.rand(1, 1, 128, 128)
        targets = [dict(labels=torch.tensor([1]), boxes=torch.tensor([[.5, .5, .2, .2]]))]
        criterion = DFINECriterion(HungarianMatcher(
            dict(cost_class=2, cost_bbox=5, cost_giou=2), use_focal_loss=True),
            dict(loss_vfl=1, loss_bbox=5, loss_giou=2, loss_fgl=.15, loss_ddf=0),
            ['vfl', 'boxes', 'local'], num_classes=3)
        predictions = {}
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = configure_ablation(copy.deepcopy(source), variant).train()
                flags, captured = component_flags(variant), {}
                handle = (model.frontend.register_forward_hook(
                    lambda _module, _inputs, output: captured.update(output))
                    if hasattr(model, 'frontend') else None)
                context = wide_training_context(model, checkpoint_encoding=False) if flags['g5'] else nullcontext()
                torch.manual_seed(11)
                with context:
                    output = model(images, targets)
                if handle is not None:
                    handle.remove()
                self.assertEqual(output['pred_logits'].shape, (1, 300, 3))
                self.assertEqual(output['pred_boxes'].shape, (1, 300, 4))
                self.assertEqual(output['enc_aux_outputs'][0]['pred_logits'].shape[1],
                                 336 if flags['c'] else 300)
                self.assertEqual('selected_indices' in output['enc_meta'], flags['c'])
                if flags['c']:
                    self.assertEqual(output['enc_meta']['selected_indices'].shape, (1, 300))
                if captured:
                    self.assertFalse(captured['content'].requires_grad)
                    self.assertFalse(captured['boxes_unact'].requires_grad)
                    self.assertTrue(captured['enc_logits'].requires_grad)
                    self.assertTrue(captured['enc_boxes'].requires_grad)
                if flags['q']:
                    self.assertTrue(model.boundary_content.last_stats['dn_exact'])
                    self.assertGreater(model.boundary_content.last_stats['dn_queries'], 0)
                    self.assertEqual(float(model.boundary_content.last_stats['ordinary_relative_change']), 0.)
                losses = criterion(output, targets)
                self.assertTrue(all(torch.isfinite(value).all() for value in losses.values()))
                self.assertIn('loss_vfl_enc_0', losses)
                self.assertTrue(any('_dn_' in key for key in losses))
                self.assertTrue(all(float(value.detach()) == 0 for key, value in losses.items()
                                    if 'loss_ddf' in key))
                predictions[variant] = {key: output[key].detach().clone()
                                        for key in ('pred_logits', 'pred_boxes')}
        for plain, with_q in (('baseline', 'q'), ('c', 'cq'), ('g5', 'g5_q'), ('g5_c', 'g5_cq')):
            for key in predictions[plain]:
                torch.testing.assert_close(predictions[plain][key], predictions[with_q][key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
