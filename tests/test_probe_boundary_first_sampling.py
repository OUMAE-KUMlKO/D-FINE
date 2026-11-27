"""Preflight checks distinguish sampling gradients from native C score gradients."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import torch


class FirstSamplingPreflightTests(unittest.TestCase):
    def probe(self):
        path = Path(__file__).resolve().parents[1] / 'tools/probe_boundary_first_sampling.py'
        self.assertTrue(path.exists(), 'The first-sampling GPU preflight must exist')
        spec = importlib.util.spec_from_file_location('probe_first_sampling', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_gradient_audit_requires_initial_zero_evidence_then_opens_it(self):
        probe = self.probe()
        good = {'weight': torch.ones(2), 'evidence': torch.zeros(2)}
        self.assertEqual(probe.validate_sampling_gradients(good, 0)['evidence'], 0.)
        with self.assertRaisesRegex(AssertionError, 'evidence'):
            probe.validate_sampling_gradients(good, 1)
        good['evidence'] = torch.ones(2)
        with self.assertRaisesRegex(AssertionError, 'evidence'):
            probe.validate_sampling_gradients(good, 0)
        self.assertGreater(probe.validate_sampling_gradients(good, 1)['evidence'], 0.)
        for name in good:
            for invalid in (None, torch.full((2,), float('nan'))):
                with self.subTest(name=name), self.assertRaises(AssertionError):
                    probe.validate_sampling_gradients(dict(good, **{name: invalid}), 1)

    def observations(self):
        delta = torch.full((1, 300, 8, 3, 2), .5)
        original = torch.zeros(1, 303, 8, 12, 2)
        locations = original.clone()
        locations[:, 3:, :, :3] += delta / torch.tensor([640., 800.])
        inputs = dict(delta_pixels=delta, input_size=(800, 640))
        attention = dict(original_locations=original, locations=locations, num_denoising=3)
        return inputs, attention

    def test_sampling_audit_checks_dn_prefix_stride8_and_input_pixel_conversion(self):
        probe = self.probe()
        inputs, attention = self.observations()
        report = probe.audit_sampling_observation(inputs, attention)
        self.assertEqual(report['dn_queries'], 3)
        self.assertTrue(report['dn_unchanged'])
        self.assertTrue(report['other_levels_unchanged'])
        for query, point in ((0, 0), (3, 4)):
            inputs, attention = self.observations()
            attention['locations'][0, query, 0, point, 0] += .01
            with self.subTest(query=query, point=point), self.assertRaises(AssertionError):
                probe.audit_sampling_observation(inputs, attention)
        inputs, attention = self.observations()
        inputs['delta_pixels'].fill_(2.01)
        with self.assertRaises(AssertionError):
            probe.audit_sampling_observation(inputs, attention)

    def test_localization_losses_exclude_encoder_pool_and_denoising(self):
        probe = self.probe()
        losses = {key: torch.tensor(1., requires_grad=True) for key in
                  ('loss_bbox_pre', 'loss_giou_pre', 'loss_bbox_aux_0', 'loss_giou_aux_0',
                   'loss_bbox_enc_0', 'loss_giou_enc_0', 'loss_bbox_dn_pre', 'loss_giou_dn_0')}
        groups = probe.localization_groups(losses)
        self.assertEqual(set(groups), {'pre_boxes', 'first_layer'})
        self.assertEqual(groups['pre_boxes'][0], ('loss_bbox_pre', 'loss_giou_pre'))
        self.assertEqual(groups['first_layer'][0], ('loss_bbox_aux_0', 'loss_giou_aux_0'))
        gradients = torch.autograd.grad(sum(value for _, value in groups.values()),
                                        tuple(losses.values()), allow_unused=True)
        for name, gradient in zip(losses, gradients):
            self.assertEqual(gradient is None, '_enc_' in name or '_dn_' in name)

    def test_real_decoder_observer_supports_identity_and_dn_sampling_audits(self):
        from tests import test_boundary_first_sampling as fixture
        probe = self.probe()
        model = fixture.BoundaryFirstSamplingTest().make_model()
        images = torch.randn(1, 16, 160, 192)
        result = probe.check_initial_identity(model, images)
        self.assertTrue(result['passed'])
        self.assertIsNone(model.first_sampling_observer)
        observer = probe.Observer()
        model.train()
        model.first_sampling_observer = observer
        with torch.no_grad():
            model.first_sampling_head.projection.weight.normal_(std=.01)
        targets = [{'labels': torch.tensor([0, 1]),
                    'boxes': torch.tensor([[.3, .4, .1, .15], [.6, .7, .08, .1]])}]
        model(images, targets)
        result = probe.audit_sampling_observation(observer.events['sampling_input'],
                                                   observer.events['first_attention'])
        self.assertGreater(result['dn_queries'], 0)
        self.assertGreater(result['max_abs_delta_pixels'], 0)

    def test_gpu_entry_resizes_only_eval_identity_and_keeps_training_at_800(self):
        probe = self.probe()
        training_images = torch.ones(2, 3, 800, 800)

        class Loader:
            collate_fn = SimpleNamespace(scales=[])
            def set_epoch(self, epoch):
                pass
            def __iter__(self):
                yield SimpleNamespace(to=lambda device: training_images), []

        class StopAfterIdentity(Exception):
            pass

        model = mock.Mock()
        cfg = SimpleNamespace(train_dataloader=Loader())
        report = {}
        with mock.patch.object(probe, 'build_model', return_value=(cfg, model, {})), \
                mock.patch('torch.cuda.set_device'), mock.patch('torch.cuda.reset_peak_memory_stats'), \
                mock.patch.object(probe, 'check_initial_identity', return_value={'passed': True}) as identity, \
                mock.patch.object(probe, 'set_training_mode', side_effect=StopAfterIdentity):
            with self.assertRaises(StopAfterIdentity):
                probe.run('unused.yml', 'unused.pth', report)
        self.assertEqual(tuple(identity.call_args.args[1].shape), (2, 3, 640, 640))
        self.assertEqual(report['training_input_shape'], [2, 3, 800, 800])
        self.assertEqual(tuple(training_images.shape), (2, 3, 800, 800))
        self.assertTrue(bool((training_images == 1).all()))


if __name__ == '__main__':
    unittest.main()
