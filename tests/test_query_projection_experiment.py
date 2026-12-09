"""Projection supervision keeps detector training and paired targets comparable."""
import importlib
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn


def protocol():
    name = 'tools.query_projection_experiment'
    assert importlib.util.find_spec(name) is not None, 'projection pair protocol is not implemented'
    return importlib.import_module(name)


class Fixture(nn.Module):
    def __init__(self, projection=True):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.decoder = nn.Module()
        layer = nn.Module()
        layer.gateway = nn.Sequential(nn.Linear(512, 512), nn.LayerNorm(256))
        layer.linear1 = nn.Linear(256, 1024)
        layer.linear2 = nn.Linear(1024, 256)
        layer.norm3 = nn.LayerNorm(256)
        layer.self_attn = nn.Linear(2, 2)
        self.decoder.decoder.layers = nn.ModuleList([layer, nn.Linear(2, 2)])
        self.first_sampling_head = nn.Linear(2, 2)
        self.refiner = nn.Module()
        self.refiner.heads = nn.ModuleList([nn.Linear(2, 2) for _ in range(6)])
        self.refiner.first_layer_enabled = True
        self.bn = nn.BatchNorm1d(2)
        for index in range(1272 - len(self.state_dict())):
            self.register_buffer(f'original_buffer_{index}', torch.zeros(()))
        if projection:
            from tools.query_instance_projection import install_projection
            install_projection(self)


def endpoint(model, arm='projected'):
    return dict(checkpoint_role='query_projection_pair', arm=arm, completed_epochs=3,
        epoch=2, optimizer_updates=1212, skipped_updates=0, first_g5_enabled=True,
        projection_supervision=arm == 'projected',
        model={name: value.clone() for name, value in model.state_dict().items()},
        raw_metrics={'coco_eval_bbox': [.3] * 12})


class ProjectionProtocolTests(unittest.TestCase):
    def test_both_arms_keep_receiver_and_only_projected_trains_projection(self):
        p, model = protocol(), Fixture()
        original = {key: value.clone() for key, value in model.state_dict().items()}
        receiver_ids = None
        for arm in p.ARMS:
            model.train()
            model.refiner.first_layer_enabled = False
            for parameter in model.parameters():
                parameter.grad = torch.ones_like(parameter)
            selected = p.configure_trainable(model, arm)
            receiver = p.receiver_parameters(selected)
            self.assertEqual(len(receiver), 10)
            self.assertEqual(sum(value.numel() for value in receiver.values()), 789248)
            current_ids = {name: id(value) for name, value in receiver.items()}
            self.assertEqual(current_ids, receiver_ids or current_ids)
            receiver_ids = current_ids
            expected = set(receiver) | (set(p.PROJECTION_SHAPES) if arm == 'projected' else set())
            self.assertEqual(set(selected), expected)
            self.assertEqual(model.query_projection_arm, arm)
            self.assertFalse(model.bn.training)
            self.assertFalse(model.refiner.first_layer_enabled)
            for name, parameter in model.named_parameters():
                self.assertEqual(parameter.requires_grad, name in expected)
                self.assertIsNone(parameter.grad)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, original[name], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, 'arm'):
            p.set_arm(model, 'instance')

    def test_projection_gradients_do_not_change_receiver_clipping(self):
        p, model = protocol(), Fixture()
        receiver_after = []
        for arm in p.ARMS:
            selected = p.configure_trainable(model, arm)
            optimizer = p.optimizer_for(selected)
            expected = [('decoder', 1e-5, 1.25e-4)]
            if arm == 'projected':
                expected.append(('projection', 1e-4, 1.25e-4))
            self.assertEqual([(g['name'], g['lr'], g['weight_decay'])
                              for g in optimizer.param_groups], expected)
            for name, parameter in selected.items():
                parameter.grad = torch.full_like(parameter, 1000. if name.startswith(p.PROJECTION_PREFIX) else 2.)
            norms = p.clip_groups(selected)
            self.assertAlmostEqual(norms['decoder'], (4. * 789248) ** .5, places=3)
            receiver_after.append({name: parameter.grad.clone()
                                   for name, parameter in p.receiver_parameters(selected).items()})
            if arm == 'projected':
                self.assertGreater(norms['projection'], 100000.)
            next(iter(selected.values())).grad = None
            with self.assertRaisesRegex(RuntimeError, 'gradient'):
                p.clip_groups(selected)
        for name in receiver_after[0]:
            torch.testing.assert_close(receiver_after[0][name], receiver_after[1][name], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            p.optimizer_for(dict(selected, unrelated=nn.Parameter(torch.ones(1))))

    def test_build_adds_only_four_projection_tensors_to_strict_base(self):
        p, model = protocol(), Fixture(projection=False)
        source = {name: value.clone() for name, value in model.state_dict().items()}
        cfg = SimpleNamespace()
        provenance = dict(component='model', state_tensors=1272, strict_load=True,
            initialized_new_keys=[], trainable_parameters=789248, trainable_tensors=10)
        with patch.object(p, 'build_instance_model', return_value=(cfg, model, provenance)):
            _, built, result = p.build_model('config', 'checkpoint')
        self.assertIs(built, model)
        self.assertEqual(set(model.state_dict()) - set(source), set(p.PROJECTION_SHAPES))
        self.assertEqual(result['new_parameters'], 41152)
        self.assertEqual(result['initialized_new_keys'], sorted(p.PROJECTION_SHAPES))
        self.assertEqual(result['original_tensors'], 1272)
        for name, value in source.items():
            torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)

    def test_endpoint_loads_raw_projection_and_requires_exact_endpoint_role(self):
        p, model = protocol(), Fixture()
        checkpoint = endpoint(model)
        checkpoint['ema'] = {'module': {name: value + 1 for name, value in checkpoint['model'].items()}}
        model.instance_projection.fc1.weight.data.add_(3)
        self.assertEqual(p.load_experiment_state(model, checkpoint, 'projected'), checkpoint['raw_metrics'])
        torch.testing.assert_close(model.instance_projection.fc1.weight,
                                   checkpoint['model']['instance_projection.fc1.weight'], rtol=0, atol=0)
        for key, value in [('checkpoint_role', 'query_instance_pair'), ('arm', 'direct'),
                           ('completed_epochs', 2), ('epoch', 1), ('optimizer_updates', 1211),
                           ('skipped_updates', 1), ('projection_supervision', False),
                           ('first_g5_enabled', False)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.load_experiment_state(model, dict(checkpoint, **{key: value}), 'projected')
        broken = dict(checkpoint['model'])
        broken.pop('instance_projection.fc1.weight')
        with self.assertRaises(RuntimeError):
            p.load_experiment_state(model, dict(checkpoint, model=broken), 'projected')
        direct = dict(checkpoint, arm='direct', projection_supervision=False)
        self.assertEqual(p.load_experiment_state(model, direct, 'direct'), checkpoint['raw_metrics'])

    def test_control_reference_accepts_only_original_detector_state(self):
        p, model = protocol(), Fixture()
        checkpoint = endpoint(model, 'direct')
        checkpoint.update(checkpoint_role='query_instance_pair', arm='control', instance_loss_enabled=False)
        checkpoint['model'] = {name: value for name, value in checkpoint['model'].items()
                               if not name.startswith(p.PROJECTION_PREFIX)}
        original_projection = deepcopy(model.instance_projection.state_dict())
        model.first_sampling_head.weight.data.add_(3)
        self.assertEqual(p.load_control_reference(model, checkpoint), checkpoint['raw_metrics'])
        for name, value in checkpoint['model'].items():
            torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
        for name, value in model.instance_projection.state_dict().items():
            torch.testing.assert_close(value, original_projection[name], rtol=0, atol=0)
        for key, value in [('checkpoint_role', 'query_projection_pair'), ('arm', 'instance'),
                           ('instance_loss_enabled', True), ('epoch', 1), ('optimizer_updates', 1211)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.load_control_reference(model, dict(checkpoint, **{key: value}))
        broken = dict(checkpoint['model'])
        broken.pop('first_sampling_head.weight')
        broken['unrelated'] = torch.zeros(())
        with self.assertRaises(ValueError):
            p.load_control_reference(model, dict(checkpoint, model=broken))

    def test_projected_diagnostics_share_frozen_projection_teacher_and_cohort(self):
        p = protocol()
        target = dict(image_id=torch.tensor(1),
            boxes=torch.tensor([[10., 10., 30., 30.], [60., 60., 80., 80.], [10., 60., 30., 80.]]),
            labels=torch.tensor([0, 0, 1]), orig_size=torch.tensor([100, 100]), area=torch.tensor([400.] * 3))
        loader = SimpleNamespace(targets=[target], input_size_hw=(100, 100))
        indices = [(torch.arange(3), torch.arange(3))]
        projection = nn.Linear(256, 64, bias=False)
        with torch.no_grad():
            projection.weight.zero_()
            projection.weight[:4, :4] = torch.eye(4)
        capture = p.ProjectionPairCapture(loader, lambda *_: {'indices': indices}, projection)
        self.assertFalse(any(value.requires_grad for value in capture.projection.parameters()))
        self.assertEqual(next(capture.projection.parameters()).device.type, 'cpu')
        boxes = torch.tensor([[[.2, .2, .2, .2], [.7, .7, .2, .2], [.2, .7, .2, .2]]])
        logits = torch.tensor([[[2., 0.], [2., 0.], [0., 2.]]])
        keys = torch.zeros(1, 3, 256)
        keys[0, :, :4] = torch.tensor([[1., -1., 0., 0.], [-1., 1., 0., 0.], [0., 0., 1., -1.]])
        for second in (False, True):
            capture.second = second
            capture.features.early = keys.clone() if second else -keys
            capture.features.late = -keys if second else keys.clone()
            capture.current = dict(pre_boxes=boxes + (.3 if second else 0), first_g5=boxes.clone(),
                locations=torch.zeros(1, 3, 8, 12, 2), selected_indices=torch.arange(3)[None],
                common={'pred_boxes': boxes.clone(), 'pred_logits': logits.clone()})
            if second:
                projection.weight.data.zero_()
            capture.finish(None, (), dict(pred_boxes=boxes + (.3 if second else 0),
                                          pred_logits=-logits if second else logits.clone()))
        for name in ('representation', 'projected_representation'):
            stats = capture.records[0][name]
            for side in ('off', 'on'):
                self.assertEqual(stats[side]['anchor_count'], 3)
                self.assertEqual(stats[side]['anchors_with_negatives'], 2)
            self.assertAlmostEqual(stats['off']['positive_cosine_sum'], -3., places=5)
            self.assertAlmostEqual(stats['on']['positive_cosine_sum'], 3., places=5)
            self.assertAlmostEqual(stats['on']['margin_sum'], 4., places=5)
        self.assertEqual(capture.reference[0]['early_features'].shape[-1], 256)
        template = capture.records[0]
        capture.records = [dict(deepcopy(template), image_id=index) for index in range(548)]
        report, records = capture.result()
        self.assertEqual(len(records), 548)
        for name in ('representation', 'projected_representation'):
            self.assertEqual(report[name]['on']['anchor_count'], 1644)
            self.assertEqual(report[name]['on']['anchors_with_negatives'], 1096)
            self.assertAlmostEqual(report[name]['on']['margin_mean'], 2., places=5)
        self.assertIn('same frozen projection', report['projected_representation']['definition'])


if __name__ == '__main__':
    unittest.main()
