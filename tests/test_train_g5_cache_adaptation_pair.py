import importlib
import importlib.util
import unittest

import torch
from torch import nn


def fake_model():
    model = nn.Module()
    model.backbone = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    model.encoder = nn.Linear(2, 2)
    model.frontend = nn.Linear(2, 2)
    model.first_sampling_head = nn.Linear(2, 2)
    model.boundary_content = nn.Module()
    model.boundary_content.head = nn.Linear(2, 2)
    model.decoder = nn.Module()
    model.decoder.decoder = nn.Module()
    model.decoder.decoder.layers = nn.ModuleList([nn.Linear(2, 2) for _ in range(6)])
    model.decoder.decoder.lqe_layers = nn.ModuleList([nn.Linear(2, 2) for _ in range(6)])
    for name in ('query_pos_head', 'pre_bbox_head', 'dec_bbox_head', 'dec_score_head',
                 'enc_output', 'enc_score_head', 'enc_bbox_head', 'input_proj',
                 'denoising_class_embed'):
        setattr(model.decoder, name, nn.Linear(2, 2))
    # Frozen aliases must not disappear when building the state audit.
    model.decoder.alias = model.decoder.enc_output
    model.refiner = nn.Module()
    model.refiner.heads = nn.ModuleList()
    for _ in range(6):
        head = nn.Module()
        for name in ('projection', 'strip_encoder', 'edge_fusion', 'query_projection', 'score_head'):
            setattr(head, name, nn.Linear(2, 2))
        model.refiner.heads.append(head)
    return model


class FakeScaler:
    def __init__(self):
        self.scale_value, self.tracker, self.steps = 256., 7, 0

    def get_scale(self):
        return self.scale_value

    def get_backoff_factor(self):
        return .5

    def step(self, optimizer):
        self.steps += 1
        optimizer.step()

    def update(self, new_scale=None):
        if new_scale is None:
            self.tracker += 1
        else:
            self.scale_value = new_scale

    def state_dict(self):
        return {'scale': self.scale_value, '_growth_tracker': self.tracker}

    def load_state_dict(self, state):
        self.scale_value, self.tracker = state['scale'], state['_growth_tracker']


class G5PairTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.train_g5_cache_adaptation_pair'),
                             'G5 shared-evidence paired runner is missing')
        self.module = importlib.import_module('tools.train_g5_cache_adaptation_pair')

    def test_initial_metrics_accept_roundoff_but_reject_substantive_change(self):
        expected = [.3] * 12
        actual = expected.copy()
        actual[0] += 3.602259693313847e-8
        self.assertLess(self.module.initial_metric_deviation(actual, expected), 1e-6)
        actual[0] = .3001
        with self.assertRaisesRegex(RuntimeError, 'reproduction'):
            self.module.initial_metric_deviation(actual, expected)

    def test_trainable_whitelist_excludes_c_content_sampling_and_unused_shared_encoders(self):
        models, scopes = self.module.make_paired_models(fake_model())
        decoder_prefixes = ('decoder.decoder.layers.', 'decoder.decoder.lqe_layers.',
                            'decoder.query_pos_head.', 'decoder.pre_bbox_head.',
                            'decoder.dec_bbox_head.', 'decoder.dec_score_head.')
        for arm, model in models.items():
            self.assertFalse(model.backbone.training)
            self.assertFalse(model.encoder.training)
            self.assertFalse(model.backbone[1].training)
            self.assertFalse(model.checkpoint_strips)
            for name, parameter in model.named_parameters(remove_duplicate=False):
                expected = name.startswith(decoder_prefixes) or name.startswith('refiner.heads.')
                if arm == 'shared' and name.startswith('refiner.heads.'):
                    _, _, layer, component, *_ = name.split('.')
                    if int(layer) > 0 and component in ('projection', 'strip_encoder', 'edge_fusion'):
                        expected = False
                self.assertEqual(parameter.requires_grad, expected, f'{arm}: {name}')
            self.assertEqual(set(scopes[arm]['trainable_names']),
                             {name for name, parameter in model.named_parameters() if parameter.requires_grad})
        for name, tensor in models['control'].state_dict().items():
            other = models['shared'].state_dict()[name]
            self.assertTrue(torch.equal(tensor, other))
            self.assertNotEqual(tensor.data_ptr(), other.data_ptr())

    def test_frozen_snapshot_covers_shared_aliases_and_buffers(self):
        models, _ = self.module.make_paired_models(fake_model())
        model = models['shared']
        frozen = self.module.snapshot_frozen_state(model)
        self.assertIn('decoder.alias.weight', frozen)
        self.assertIn('backbone.1.running_mean', frozen)
        self.assertIn('refiner.heads.5.projection.weight', frozen)
        self.module.check_frozen_state(model, frozen)
        with torch.no_grad():
            model.decoder.alias.weight.add_(1)
        with self.assertRaisesRegex(RuntimeError, 'Frozen'):
            self.module.check_frozen_state(model, frozen)

    def test_nonfinite_either_arm_skips_both_then_both_can_update(self):
        parameters = {arm: nn.Parameter(torch.tensor(1.)) for arm in self.module.ARMS}
        optimizers = {arm: torch.optim.SGD([parameter], lr=.1) for arm, parameter in parameters.items()}
        scalers = {arm: FakeScaler() for arm in self.module.ARMS}
        for parameter in parameters.values():
            parameter.grad = torch.tensor(2.)
        parameters['shared'].grad = torch.tensor(float('inf'))
        finite = all(bool(torch.isfinite(parameter.grad)) for parameter in parameters.values())
        self.assertFalse(self.module.paired_optimizer_step(optimizers, scalers, finite))
        for arm in self.module.ARMS:
            self.assertEqual(parameters[arm].item(), 1.)
            self.assertEqual(scalers[arm].steps, 0)
            self.assertEqual(scalers[arm].get_scale(), 128.)
            self.assertEqual(scalers[arm].tracker, 0)
            parameters[arm].grad = torch.tensor(2.)
        self.assertTrue(self.module.paired_optimizer_step(optimizers, scalers, True))
        for arm in self.module.ARMS:
            self.assertAlmostEqual(parameters[arm].item(), .8)
            self.assertEqual(scalers[arm].steps, 1)

    def test_checkpoint_identifies_raw_component_and_required_cache_mode(self):
        models, scopes = self.module.make_paired_models(fake_model())
        model = models['shared']
        optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad])
        payload = self.module.checkpoint_payload('shared', model, optimizer, FakeScaler(), scopes['shared'],
            {'source_checkpoint': '/source/best_ema.pth', 'initialization_component': 'ema'},
            {'epoch': 0, 'completed_epochs': 1, 'metrics': [.3]*12})
        self.assertEqual(payload['cache_mode'], 'shared_evidence')
        self.assertEqual(payload['initialization_component'], 'ema')
        self.assertEqual(payload['evaluation_component'], 'model')
        self.assertFalse(payload['new_ema'])
        self.assertEqual(set(payload['model']), set(model.state_dict()))
        self.assertEqual(payload['training_scope'], scopes['shared'])
        self.assertIn('G5CacheDiagnostic', payload['load_instructions'])


if __name__ == '__main__':
    unittest.main()
