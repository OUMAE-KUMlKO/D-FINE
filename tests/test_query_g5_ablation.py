import copy
import unittest

import torch
from torch import nn

from src.zoo.dfine.all_layer_strip import LayerStripHeads
from tests.test_query_ablation_no_g5 import source_model
from tools.query_g5_ablation import configure_g5_query_ablation
from tools.train_g5_wide_evidence_full120 import (
    freeze_unused_encoders, validate_cache_counts, wide_training_context,
)


class G5QueryAblationTests(unittest.TestCase):
    def test_live_native_q_and_six_shared_g5_heads(self):
        torch.manual_seed(7)
        source = source_model()
        source.feature_level = 0
        source.refiner = LayerStripHeads(6, in_channels=256, query_dim=256, hidden_dim=4,
                                         num_points=3, query_fusion='channel_gate')
        model = configure_g5_query_ablation(source)
        self.assertIs(model.refiner, source.refiner)
        self.assertIs(model.first_sampling_head, source.first_sampling_head)
        self.assertEqual(list(model.frontend.state_dict()), ['projection.weight', 'projection.bias'])
        self.assertEqual(len(model.state_dict()), len(source.state_dict()) + 6)
        self.assertEqual(sum(p.numel() for p in model.boundary_content.parameters()), 75936)
        freeze_unused_encoders(model)
        ema = copy.deepcopy(model)
        self.assertIs(ema.decoder.decoder.layers[0].cross_attn.ms_deformable_attn_core.__self__,
                      ema.boundary_content)
        self.assertIsNot(ema.refiner.heads[0], model.refiner.heads[0])
        events = []
        model.first_sampling_observer = lambda event, payload: events.append(event)
        # A nonzero final score weight makes the shared encoder gradient observable on step zero.
        for head in model.refiner.heads:
            nn.init.normal_(head.score_head[-1].weight, std=.03)
        images = torch.rand(1, 1, 128, 128)
        targets = [dict(labels=torch.tensor([1]), boxes=torch.tensor([[.5, .5, .2, .2]]))]
        with wide_training_context(model) as diagnostic:
            out = model(images, targets)
            self.assertEqual(out['enc_aux_outputs'][0]['pred_logits'].shape[1], 300)
            self.assertNotIn('selected_indices', out['enc_meta'])
            self.assertIn('sampling_input', events)
            self.assertIn('first_attention', events)
            self.assertTrue(model.boundary_content.last_stats['dn_exact'])
            self.assertGreater(model.boundary_content.last_stats['dn_queries'], 0)
            self.assertEqual(float(model.boundary_content.last_stats['ordinary_relative_change']), 0.)
            loss = out['pred_boxes'].sum() + out['pred_logits'].square().mean()
            loss.backward()
            report = validate_cache_counts(diagnostic.report())
            self.assertEqual(report['wide_band']['last_encoding_image_size'], [128, 128])
        for parameter in (model.first_sampling_head.projection.weight,
                          model.boundary_content.head.content_out[0].weight,
                          model.refiner.heads[0].projection.weight,
                          model.refiner.heads[-1].score_head[-1].weight):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.abs().sum().item(), 0.)
        self.assertFalse(ema.boundary_content.last_stats)
