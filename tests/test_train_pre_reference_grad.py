"""The paired gradient experiment may update only the existing sampling projection."""
from copy import deepcopy
import importlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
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
        self.first_sampling_enabled = True


class PreReferenceTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = importlib.import_module('tools.train_pre_reference_grad')

    def test_reference_gradient_allows_final_only_but_keeps_pre_objective_guard(self):
        for objective in ('all','final_boxes','final_pre_boxes','final_matched_boxes'):
            args = SimpleNamespace(objective=objective,pre_loss_scale=1.,pre_reference_grad=1)
            with self.subTest(objective=objective), \
                    mock.patch('argparse.ArgumentParser.parse_args',return_value=args), \
                    mock.patch.object(self.runner.dist_utils,'setup_distributed',
                                      side_effect=RuntimeError('distributed boundary')) as setup:
                if objective in ('final_pre_boxes','final_matched_boxes'):
                    with self.assertRaises(ValueError):
                        self.runner.main()
                    setup.assert_not_called()
                else:
                    with self.assertRaisesRegex(RuntimeError,'distributed boundary'):
                        self.runner.main()
                    setup.assert_called_once_with(seed=0)

    def test_final_matched_objective_uses_only_new_weighted_losses(self):
        matched, union = torch.tensor(2., requires_grad=True), torch.tensor(3., requires_grad=True)
        losses = dict(loss_bbox_final_match=5*matched.square(), loss_giou_final_match=2*matched,
                      loss_bbox=union.square(), loss_giou=union, loss_vfl=union*matched)
        selected = self.runner.training_objective(losses, 'final_matched_boxes')
        self.assertEqual(selected.item(), 24.)
        gradients = torch.autograd.grad(selected, (matched, union), allow_unused=True)
        self.assertEqual(gradients[0].item(), 22.)
        self.assertIsNone(gradients[1])

    def test_objective_selects_final_gradients_without_mutating_weighted_losses(self):
        final = torch.tensor(2., requires_grad=True)
        auxiliary = torch.tensor(3., requires_grad=True)
        losses = {'loss_bbox': 5 * final.square(), 'loss_giou': 2 * final,
                  'loss_bbox_aux_0': auxiliary.square(), 'loss_vfl': auxiliary * final}
        originals = dict(losses)
        selected = self.runner.training_objective(losses, 'final_boxes')
        final_grad, auxiliary_grad = torch.autograd.grad(selected, (final, auxiliary),
                                                         allow_unused=True, retain_graph=True)
        self.assertEqual(selected.item(), 24.)
        self.assertEqual(final_grad.item(), 22.)
        self.assertIsNone(auxiliary_grad)
        all_loss = self.runner.training_objective(losses, 'all')
        torch.testing.assert_close(all_loss, sum(losses.values()), rtol=0, atol=0)
        all_grads = torch.autograd.grad(all_loss, (final, auxiliary))
        self.assertEqual(all_grads[0].item(), 25.)
        self.assertEqual(all_grads[1].item(), 8.)
        self.assertEqual(losses.keys(), originals.keys())
        self.assertTrue(all(losses[key] is value for key, value in originals.items()))
        with self.assertRaises(ValueError):
            self.runner.training_objective(losses, 'unknown')

    def test_final_pre_objective_trains_ordinary_pre_but_excludes_auxiliary_and_dn(self):
        final, pre, aux, dn = [torch.tensor(v, requires_grad=True) for v in (2., 3., 4., 5.)]
        losses = dict(loss_bbox=5*final.square(), loss_giou=2*final,
                      loss_bbox_pre=5*pre.square(), loss_giou_pre=2*pre,
                      loss_bbox_aux_0=aux.square(), loss_vfl=aux*final,
                      loss_bbox_dn_pre=dn.square(), loss_giou_dn_pre=dn*pre)
        original = dict(losses)
        objective = self.runner.training_objective(losses, 'final_pre_boxes')
        self.assertEqual(objective.item(), 75.)
        gradients = torch.autograd.grad(objective, (final, pre, aux, dn), allow_unused=True)
        self.assertEqual(gradients[0].item(), 22.)
        self.assertEqual(gradients[1].item(), 32.)
        self.assertIsNone(gradients[2])
        self.assertIsNone(gradients[3])
        self.assertTrue(all(losses[key] is value for key, value in original.items()))

    def test_pre_scale_changes_only_pre_gradient_and_zero_matches_final_only(self):
        final, pre = torch.tensor(2., requires_grad=True), torch.tensor(3., requires_grad=True)
        losses = dict(loss_bbox=5*final.square(), loss_giou=2*final,
                      loss_bbox_pre=5*pre.square(), loss_giou_pre=2*pre)
        default = self.runner.training_objective(losses, 'final_pre_boxes')
        explicit = self.runner.training_objective(losses, 'final_pre_boxes', pre_loss_scale=1.)
        torch.testing.assert_close(default, explicit, rtol=0, atol=0)
        rounded = {key: torch.tensor(value) for key, value in dict(
            loss_bbox=1e8, loss_giou=0., loss_bbox_pre=4., loss_giou_pre=4.).items()}
        legacy = (rounded['loss_bbox'] + rounded['loss_giou']
                  + rounded['loss_bbox_pre'] + rounded['loss_giou_pre'])
        torch.testing.assert_close(self.runner.training_objective(rounded, 'final_pre_boxes'),
                                   legacy, rtol=0, atol=0)
        scaled = self.runner.training_objective(losses, 'final_pre_boxes', pre_loss_scale=.2)
        self.assertAlmostEqual(scaled.item(), 34.2, places=5)
        final_grad, pre_grad = torch.autograd.grad(scaled, (final, pre), retain_graph=True)
        self.assertEqual(final_grad.item(), 22.)
        self.assertAlmostEqual(pre_grad.item(), 6.4, places=5)
        zero = self.runner.training_objective(losses, 'final_pre_boxes', pre_loss_scale=0.)
        original_final = self.runner.training_objective(losses, 'final_boxes')
        torch.testing.assert_close(zero, original_final, rtol=0, atol=0)
        zero_grads = torch.autograd.grad(zero, (final, pre), allow_unused=True)
        self.assertEqual(zero_grads[0].item(), 22.)
        self.assertIsNone(zero_grads[1])

    def test_invalid_pre_scale_rejected_by_objective_and_cli_before_distributed_init(self):
        losses = dict(loss_bbox=torch.tensor(1.), loss_giou=torch.tensor(2.),
                      loss_bbox_pre=torch.tensor(3.), loss_giou_pre=torch.tensor(4.))
        for scale in (-.1, float('nan'), float('inf'), -float('inf')):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                self.runner.training_objective(losses, 'final_pre_boxes', pre_loss_scale=scale)
            args = SimpleNamespace(objective='final_pre_boxes', pre_loss_scale=scale, pre_reference_grad=0)
            with mock.patch('argparse.ArgumentParser.parse_args', return_value=args), \
                    mock.patch.object(self.runner.dist_utils, 'setup_distributed') as setup:
                with self.assertRaises(ValueError):
                    self.runner.main()
                setup.assert_not_called()
        for objective in ('all', 'final_boxes'):
            with self.subTest(objective=objective), self.assertRaises(ValueError):
                self.runner.training_objective(losses, objective, pre_loss_scale=.2)

    def test_load_is_strict_and_only_existing_projection_trains(self):
        model = TinyModel()
        source = dict(epoch=83, metrics={'coco_eval_bbox': [.3]*12},
                      ema={'module': deepcopy(model.state_dict())})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'best.pth'
            torch.save(source, path)
            model.first_sampling_head.projection.weight.data.add_(1)
            result = self.runner.load_initial_state(model, path)
            self.assertEqual(result['trainable_parameters'], 18432)
            self.assertEqual(result['initialized_new_keys'], [])
            self.assertEqual(result['checkpoint_component'], 'ema.module')
            for name, parameter in model.named_parameters():
                self.assertEqual(parameter.requires_grad, name == self.runner.HEAD_WEIGHT)
            for key, tensor in source['ema']['module'].items():
                torch.testing.assert_close(model.state_dict()[key], tensor, rtol=0, atol=0)
            for invalid in ('epoch', 'missing', 'extra', 'shape', 'dtype'):
                bad = deepcopy(source)
                if invalid == 'epoch': bad['epoch'] = 84
                elif invalid == 'missing': bad['ema']['module'].pop(self.runner.HEAD_WEIGHT)
                elif invalid == 'extra': bad['ema']['module']['new.weight'] = torch.zeros(1)
                elif invalid == 'shape': bad['ema']['module'][self.runner.HEAD_WEIGHT] = torch.zeros(48, 32)
                else: bad['ema']['module']['base.weight'] = bad['ema']['module']['base.weight'].double()
                torch.save(bad, path)
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    self.runner.load_initial_state(model, path)

    def test_bn_and_all_other_state_remain_fixed(self):
        model = TinyModel()
        self.runner.freeze_existing(model)
        reference = self.runner.snapshot_base(model)
        self.assertNotIn(self.runner.HEAD_WEIGHT, reference)
        self.runner.set_head_training_mode(model)
        self.assertTrue(model.training)
        self.assertFalse(model.bn.training)
        model.bn(torch.randn(4, 2))
        model.first_sampling_head.projection.weight.data.add_(1)
        self.runner.assert_base_unchanged(model, reference)
        model.base.weight.data.add_(1)
        with self.assertRaisesRegex(RuntimeError, 'base.weight'):
            self.runner.assert_base_unchanged(model, reference)

    def test_ema_changes_only_existing_projection(self):
        model = TinyModel()
        self.runner.freeze_existing(model)
        reference = self.runner.snapshot_base(model)
        before = model.first_sampling_head.projection.weight.detach().clone()
        ema = self.runner.SamplingHeadEMA(model, decay=.99)
        model.first_sampling_head.projection.weight.data.add_(2)
        ema.update(model)
        torch.testing.assert_close(ema.module.first_sampling_head.projection.weight, before+.02)
        self.runner.assert_base_unchanged(ema.module, reference)
        self.assertEqual(ema.state_dict()['averaged_keys'], [self.runner.HEAD_WEIGHT])
        self.assertEqual(ema.updates, 1)
        self.assertTrue(all(not p.requires_grad for p in ema.module.parameters()))

    def test_source_eval_restores_weight_and_flags_on_success_and_failure(self):
        model = TinyModel()
        self.runner.freeze_existing(model)
        flags = [p.requires_grad for p in model.parameters()]
        trained = model.first_sampling_head.projection.weight.detach().clone()
        source = torch.full_like(trained, .7)
        expected = {'coco_eval_bbox': [.3]*12}
        for fail in (False, True):
            def evaluate(module, *args, **kwargs):
                self.assertTrue(module.first_sampling_enabled)
                torch.testing.assert_close(module.first_sampling_head.projection.weight, source)
                self.assertTrue(all(not p.requires_grad for p in module.parameters()))
                if fail: raise RuntimeError('eval failure')
                return expected, None
            with mock.patch.object(self.runner, 'evaluate', side_effect=evaluate):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, 'eval failure'):
                        self.runner.evaluate_model(model, None, None, None, None, 'cpu', 84,
                                                   source_weight=source)
                else:
                    actual = self.runner.evaluate_model(model, None, None, None, None, 'cpu', 84,
                                                         source_weight=source)
                    self.assertEqual(actual, expected)
            torch.testing.assert_close(model.first_sampling_head.projection.weight, trained, rtol=0, atol=0)
            self.assertEqual([p.requires_grad for p in model.parameters()], flags)

    def test_only_one_epoch_weak_augmentation_protocol_is_accepted(self):
        cfg = SimpleNamespace(epochs=1, yaml_cfg={
            'train_dataloader': {'total_batch_size':16, 'collate_fn':{'stop_epoch':72},
                'dataset':{'transforms':{'policy':{'epoch':72}}}},
            'val_dataloader':{'total_batch_size':32}})
        self.runner.validate_training_protocol(cfg)
        cfg.epochs = 40
        with self.assertRaises(ValueError): self.runner.validate_training_protocol(cfg)


if __name__ == '__main__':
    unittest.main()
