import copy
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from torch import nn

from tests.test_g5_cache_diagnostic import setup_model


class ImageInputModel(nn.Module):
    """Exercise image-size handling while keeping the real G5 heads small."""

    def __init__(self, detector):
        super().__init__()
        self.refiner = detector.refiner
        self._heads_forward = detector.forward
        self.checkpoint_strips = False

    def forward(self, images, feature, query, boxes):
        return self._heads_forward(feature, query, boxes)


class WideFull120Tests(unittest.TestCase):
    def setUp(self):
        name = 'tools.train_g5_wide_evidence_full120'
        self.assertIsNotNone(importlib.util.find_spec(name), 'The wide full120 entry is missing')
        self.entry = importlib.import_module(name)
        torch.set_num_threads(1)

    def test_dynamic_sizes_match_fixed_context_and_checkpoint_gradients(self):
        with setup_model() as (detector, inputs):
            model = ImageInputModel(detector).train()
            self.entry.freeze_unused_encoders(model)
            first = model.refiner.heads[0]
            with self.entry.wide_training_context(model) as diagnostic:
                for size in ((800, 800), (640, 640), (800, 800)):
                    model.zero_grad(set_to_none=True)
                    images = torch.empty(1, 3, *size)
                    with torch.autocast('cpu', dtype=torch.bfloat16):
                        outputs = model(images, *inputs)
                    outputs[-1]['calibrated_corners'].square().mean().backward()
                    report = self.entry.validate_cache_counts(diagnostic.report())
                    wide = report['wide_band']
                    self.assertEqual(wide['last_input_image_size'], list(size))
                    self.assertEqual(wide['last_encoding_image_size'], list(size))
                    self.assertGreater(wide['encode_calls'], wide['forwards'])
                    for name in ('projection', 'strip_encoder', 'edge_fusion'):
                        grads = [parameter.grad for parameter in getattr(first, name).parameters()]
                        self.assertTrue(all(grad is not None and grad.isfinite().all() for grad in grads), name)
                        self.assertGreater(sum(grad.abs().sum().item() for grad in grads), 0, name)
                    self.assertTrue(all(parameter.grad is None for head in model.refiner.heads[1:]
                                        for name in self.entry.ENCODER_PARTS
                                        for parameter in getattr(head, name).parameters()))
                    # An independent fixed-size context below checks numerical behavior.
                    last_outputs = [{key: value.detach().clone() for key, value in output.items()}
                                    for output in outputs]
                self.assertEqual(report['forwards'], 3)
                self.assertEqual(wide['input_image_sizes'], {'800x800': 2, '640x640': 1})
                self.assertEqual(set(wide['encoding_image_sizes']), {'800x800', '640x640'})
                self.assertEqual(json.loads(json.dumps(report)), report)
            with self.entry.WideBandEvidence(model, 2., image_size=(800, 800),
                    wide_chunk_size=128, collect_stats=False), \
                    self.entry.G5CacheDiagnostic(model, 'shared_evidence'), \
                    torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
                expected = model(images, *inputs)
            for actual, fixed in zip(last_outputs, expected):
                for key in actual:
                    torch.testing.assert_close(actual[key], fixed[key], rtol=0, atol=0)

    def test_context_restores_after_error_and_reports_keyword_image_size(self):
        with setup_model() as (detector, inputs):
            model = ImageInputModel(detector)
            head_module = importlib.import_module(type(model.refiner.heads[0]).__module__)
            original_encode, original_forward = head_module.encode_distribution_candidates, model.forward
            detector.fail_after_first = True
            with self.assertRaisesRegex(RuntimeError, 'deliberate forward failure'):
                with self.entry.wide_training_context(model) as diagnostic:
                    with torch.no_grad():
                        model(images=torch.empty(1, 3, 480, 640),
                              feature=inputs[0], query=inputs[1], boxes=inputs[2])
            self.assertEqual(diagnostic.report()['wide_band']['last_encoding_image_size'], [480, 640])
            self.assertIs(head_module.encode_distribution_candidates, original_encode)
            self.assertEqual(model.forward, original_forward)
            self.assertNotIn('forward', vars(model))
            self.assertIsNone(self.entry.WideBandEvidence._owner)
            self.assertIsNone(self.entry.G5CacheDiagnostic._owner)
            self.assertTrue(all('forward' not in vars(head) for head in model.refiner.heads))

    def test_wide_protocol_is_required_without_changing_shared_schedule(self):
        expected = dict(evidence_mode='wide_band', step_px=2., wide_chunk_size=128,
                        buckets=[32, 64, 128], dynamic_image_size=True)
        self.assertEqual(self.entry.WIDE_SETTINGS, expected)
        cfg = SimpleNamespace(epochs=120, yaml_cfg={
            'g5_shared_training': dict(self.entry.SETTINGS), 'g5_wide_training': dict(expected)})
        with mock.patch.object(self.entry, 'NATIVE_VALIDATE') as native_validate:
            self.entry.validate_protocol(cfg, 'sampling')
            native_validate.assert_called_once_with(cfg, 'sampling')
            self.assertEqual(cfg.epochs, 120)
            for key in expected:
                cfg.yaml_cfg['g5_wide_training'] = {name: value for name, value in expected.items() if name != key}
                with self.assertRaisesRegex(ValueError, 'wide'):
                    self.entry.validate_protocol(cfg, 'sampling')
        for key, value in expected.items():
            self.assertEqual(self.entry.POLICY[key], value)
        self.assertEqual(self.entry.POLICY['method'], 'g5_wide_evidence_scratch120')
        self.assertEqual(self.entry.PREFLIGHT_RESOLUTIONS, (800, 640, 800))
        self.assertEqual(self.entry.learning_rate_factor(72), 1.)
        self.assertAlmostEqual(self.entry.learning_rate_factor(120), .1)

    def test_checkpoint_persists_wide_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            solver = object.__new__(self.entry.WideEvidenceFull120Solver)
            solver.output_dir = Path(directory)
            solver.last_epoch = 0
            solver.provenance = dict(optimization_steps=0, **self.entry.WIDE_SETTINGS)
            solver.device = 'cpu'
            loader = SimpleNamespace(generator=torch.Generator().manual_seed(0))
            solver.train_dataloader = solver.val_dataloader = loader
            solver.state_dict = lambda: {'model': {'weight': torch.tensor([1.])}}
            solver.save_checkpoints({'completed_epochs': 1}, {'raw': True, 'ema': False})
            state = torch.load(Path(directory) / 'last.pth', weights_only=False)
            for key, value in self.entry.WIDE_SETTINGS.items():
                self.assertEqual(state[key], value)
                self.assertEqual(state['training_protocol'][key], value)
            self.assertEqual(state['cache_mode'], 'shared_evidence')
            self.assertTrue(state['checkpoint_encoding'])
            self.assertNotIn('arm', state)
            self.assertNotIn('training_scope', state)
            self.assertTrue((Path(directory) / 'epoch_001.pth').is_file())
            self.assertTrue((Path(directory) / 'best_raw.pth').is_file())

    def test_training_requires_matching_wide_preflight(self):
        self.assertTrue(hasattr(self.entry, 'validate_preflight_report'))
        report = dict(passed=True, wide_evidence_passed=True, protocol=dict(self.entry.POLICY),
                      ranks=[dict(passed=True) for _ in range(8)])
        self.entry.validate_preflight_report(report)
        changes = [('wide_evidence_passed', False), ('method', 'g5_shared_evidence_scratch120'),
                   ('step_px', 1.), ('wide_chunk_size', 32), ('buckets', [32, 64]),
                   ('dynamic_image_size', False)]
        for key, value in changes:
            invalid = copy.deepcopy(report)
            (invalid if key == 'wide_evidence_passed' else invalid['protocol'])[key] = value
            with self.assertRaisesRegex(RuntimeError, 'wide-evidence preflight'):
                self.entry.validate_preflight_report(invalid)

    def test_initial_identity_names_native_wide_content_and_ema(self):
        outputs = {'pred_boxes': torch.ones(1, 2), 'pred_logits': torch.zeros(1, 3)}
        report = self.entry.initial_prediction_comparisons(outputs, outputs, outputs, outputs)
        self.assertEqual(set(report), {'baseline_wide', 'content_on_off', 'raw_ema'})
        self.assertTrue(all(value['exact'] for pair in report.values() for value in pair.values()))


if __name__ == '__main__':
    unittest.main()
