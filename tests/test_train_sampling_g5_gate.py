"""Limited joint training must manage all selected tensors consistently."""
import importlib
import unittest
from unittest import mock

import torch
from torch import nn


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(2, 2)
        self.bn = nn.BatchNorm1d(2)
        self.first_sampling_head = nn.Module()
        self.first_sampling_head.projection = nn.Linear(384, 48, bias=False)
        self.refiner = nn.Module()
        self.refiner.heads = nn.ModuleList([nn.Module() for _ in range(6)])
        for head in self.refiner.heads:
            head.query_fusion = 'channel_gate'
            head.query_projection = nn.Linear(256, 64)


class JointGateTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = importlib.import_module('tools.train_sampling_g5_gate')

    def test_modes_select_only_requested_existing_parameters_without_resetting(self):
        model = TinyModel()
        original = {k: v.clone() for k, v in model.state_dict().items()}
        runner = self.runner
        cases = [('sampler_only', (runner.HEAD_WEIGHT,), 18432),
                 ('gate_only', runner.GATE_KEYS, 16448),
                 ('joint', (runner.HEAD_WEIGHT, *runner.GATE_KEYS), 34880)]
        for mode, expected, count in cases:
            with self.subTest(mode=mode):
                selected = runner.configure_trainable(model, mode)
                self.assertEqual(tuple(selected), expected)
                self.assertEqual(sum(p.numel() for p in selected.values()), count)
                self.assertEqual({k for k,p in model.named_parameters() if p.requires_grad}, set(expected))
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, original[key], rtol=0, atol=0)

    def test_invalid_mode_shape_or_fusion_rejected(self):
        with self.assertRaises(ValueError):
            self.runner.configure_trainable(TinyModel(), 'all')
        model = TinyModel()
        model.refiner.heads[0].query_fusion = 'concat'
        with self.assertRaises(ValueError):
            self.runner.configure_trainable(model, 'joint')
        model = TinyModel()
        model.refiner.heads[0].query_projection = nn.Linear(256, 32)
        with self.assertRaises(ValueError):
            self.runner.configure_trainable(model, 'joint')

    def test_frozen_snapshot_allows_selected_updates_and_catches_other_parameters_and_bn(self):
        runner, model = self.runner, TinyModel()
        selected = runner.configure_trainable(model, 'joint')
        reference = runner.snapshot_frozen(model, selected)
        with torch.no_grad():
            for parameter in selected.values():
                parameter.add_(1)
        self.assertTrue(runner.assert_frozen_unchanged(model, reference, selected))
        for key in ('base.weight', 'bn.running_mean', 'refiner.heads.1.query_projection.weight'):
            with self.subTest(key=key), torch.no_grad():
                value = model.state_dict()[key]
                saved = value.clone()
                value.add_(1)
                with self.assertRaisesRegex(RuntimeError, key.replace('.', r'\.')):
                    runner.assert_frozen_unchanged(model, reference, selected)
                value.copy_(saved)

    def test_ema_updates_every_selected_tensor_and_preserves_all_others(self):
        runner, model = self.runner, TinyModel()
        selected = runner.configure_trainable(model, 'joint')
        with torch.no_grad():
            for parameter in selected.values():
                parameter.fill_(1.)
        source = {k: v.clone() for k,v in model.state_dict().items()}
        ema = runner.TrainableEMA(model, selected, decay=.5)
        with torch.no_grad():
            for parameter in selected.values():
                parameter.add_(2)
            model.base.weight.add_(9)
        ema.update(model)
        for key, value in ema.module.state_dict().items():
            expected = source[key]+1 if key in selected else source[key]
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
        self.assertEqual(ema.updates, 1)
        self.assertEqual(ema.state_dict()['averaged_keys'], list(selected))
        self.assertFalse(any(p.requires_grad for p in ema.module.parameters()))

    def test_source_restore_replaces_all_selected_tensors_and_restores_flags_on_failure(self):
        runner, model = self.runner, TinyModel()
        selected = runner.configure_trainable(model, 'joint')
        source = {k: v.detach().clone() for k,v in selected.items()}
        with torch.no_grad():
            for parameter in selected.values():
                parameter.add_(3)
        trained = {k: v.detach().clone() for k,v in selected.items()}
        flags = [p.requires_grad for p in model.parameters()]

        def evaluator(*args, **kwargs):
            for key, value in source.items():
                torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            raise RuntimeError('evaluation failed')

        with mock.patch.object(runner, 'evaluate', side_effect=evaluator):
            with self.assertRaisesRegex(RuntimeError, 'evaluation failed'):
                runner.evaluate_model(model, None, None, None, None, 'cpu', 84, source_state=source)
        for key, value in trained.items():
            torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
        self.assertEqual([p.requires_grad for p in model.parameters()], flags)

    def test_group_norms_are_measured_before_combined_clipping(self):
        runner, model = self.runner, TinyModel()
        selected = runner.configure_trainable(model, 'joint')
        for key, parameter in selected.items():
            parameter.grad = torch.zeros_like(parameter)
        selected[runner.HEAD_WEIGHT].grad.flatten()[0] = 3
        selected[runner.GATE_KEYS[0]].grad.flatten()[0] = 4
        norms = runner.gradient_group_norms(selected)
        self.assertEqual(norms, {'sampler': 3., 'gate': 4.})
        norm = torch.nn.utils.clip_grad_norm_(list(selected.values()), .1)
        self.assertEqual(float(norm), 5.)


if __name__ == '__main__':
    unittest.main()
