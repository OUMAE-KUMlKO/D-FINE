import importlib
import importlib.util
import unittest

import torch
from torch.utils.data import DataLoader, DistributedSampler

from tests.test_train_g5_cache_adaptation_pair import FakeScaler, fake_model


class G5WideBandPairTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.train_g5_wide_band_pair'))
        self.trainer = importlib.import_module('tools.train_g5_wide_band_pair')

    def test_both_arms_freeze_unused_shared_encoders_and_use_same_scope(self):
        models, scopes = self.trainer.make_paired_models(fake_model())
        self.assertEqual(set(models), {'control', 'wide'})
        self.assertEqual(scopes['control']['trainable_names'], scopes['wide']['trainable_names'])
        for arm, model in models.items():
            self.assertEqual(scopes[arm]['cache_mode'], 'shared_evidence')
            self.assertFalse(model.checkpoint_strips)
            self.assertFalse(model.backbone[1].training)
            for name, parameter in model.named_parameters(remove_duplicate=False):
                if name.startswith('refiner.heads.'):
                    _, _, layer, component, *_ = name.split('.')
                    expected = layer == '0' or component in ('query_projection', 'score_head')
                else:
                    expected = name.startswith(self.trainer.DECODER_PREFIXES)
                self.assertEqual(parameter.requires_grad, expected, f'{arm}: {name}')

    def test_defaults_and_checkpoint_capture_arm_geometry_and_learning_rates(self):
        args = self.trainer.parse_args(['--phase', 'train', '--config', 'config.yml',
            '--checkpoint', 'best_ema.pth', '--reference-accuracy', 'reference.json',
            '--output-dir', 'results'])
        self.assertEqual((args.epochs, args.decoder_lr, args.g5_lr), (2, 5e-6, 5e-5))
        self.assertEqual(args.seed, 0)
        models, scopes = self.trainer.make_paired_models(fake_model())
        for arm, model in models.items():
            optimizer = self.trainer.make_optimizer(model, {'betas': [.9, .999], 'weight_decay': 1e-4},
                                                    args.decoder_lr, args.g5_lr)
            by_component = {group['component']: group['lr'] for group in optimizer.param_groups}
            self.assertEqual(by_component, {'decoder': 5e-6, 'g5': 5e-5})
            payload = self.trainer.checkpoint_payload(arm, model, optimizer, FakeScaler(), scopes[arm],
                {'source_checkpoint': '/source/best_ema.pth'}, {'epoch': 0}, seed=1)
            self.assertEqual(payload['cache_mode'], 'shared_evidence')
            self.assertEqual(payload['seed'], 1)
            self.assertEqual(payload['evaluation_component'], 'model')
            self.assertEqual(payload['initialization_component'], 'ema')
            self.assertFalse(payload['new_ema'])
            self.assertEqual(payload['learning_rates'], by_component)
            self.assertEqual(payload['wide_band_step_px'], 2. if arm == 'wide' else None)
            self.assertEqual(payload['wide_chunk_size'], 128 if arm == 'wide' else None)
            self.assertEqual('WideBandEvidence' in payload['load_instructions'], arm == 'wide')
            self.assertIn('G5CacheDiagnostic', payload['load_instructions'])

    def test_seed_changes_distributed_image_order_and_rank_worker_rng(self):
        data = torch.arange(128)
        sampler = DistributedSampler(data, num_replicas=8, rank=3)
        sampler.set_epoch(87)
        loader = DataLoader(data, sampler=sampler)
        original_order = list(sampler)
        self.trainer.seed_training_loader(loader, seed=0, rank=3)
        self.assertEqual(list(sampler), original_order)
        self.assertEqual(loader.generator.initial_seed(), 3)
        self.trainer.seed_training_loader(loader, seed=1, rank=3)
        self.assertNotEqual(list(sampler), original_order)
        self.assertEqual(loader.generator.initial_seed(), 4)

    def test_reference_metrics_follow_arm_names(self):
        control, wide = [.303292029] * 12, [.302705679] * 12
        reference = {'passed': True, 'arms': {'wide': {'metrics': wide}, 'control': {'metrics': control}},
                     'metrics': [.258] * 12}
        self.assertEqual(self.trainer.reference_metrics(reference), {'control': control, 'wide': wide})
        reference['arms']['wide']['metrics'] = [float('nan')] * 12
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.trainer.reference_metrics(reference)


if __name__ == '__main__':
    unittest.main()
