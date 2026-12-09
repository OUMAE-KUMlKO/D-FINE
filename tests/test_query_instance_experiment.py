"""The instance loss uses exactly the control receiver and original model state."""
import importlib
from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch
from torch import nn


def protocol():
    name = 'tools.query_instance_experiment'
    assert importlib.util.find_spec(name) is not None, 'instance pair protocol is not implemented'
    return importlib.import_module(name)


class Fixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.decoder = nn.Module()
        layer = nn.Module()
        layer.gateway = nn.Sequential(nn.Linear(2, 2), nn.LayerNorm(2))
        layer.linear1 = nn.Linear(2, 2)
        layer.linear2 = nn.Linear(2, 2)
        layer.norm3 = nn.LayerNorm(2)
        layer.self_attn = nn.Linear(2, 2)
        layer.cross_attn = nn.Module()
        layer.cross_attn.sampling_offsets = nn.Linear(2, 2)
        layer.cross_attn.attention_weights = nn.Linear(2, 2)
        self.decoder.decoder.layers = nn.ModuleList([layer, nn.Linear(2, 2)])
        self.first_sampling_head = nn.Linear(2, 2)
        self.refiner = nn.Module()
        self.refiner.heads = nn.ModuleList([nn.Linear(2, 2) for _ in range(6)])
        self.refiner.first_layer_enabled = True
        self.bn = nn.BatchNorm1d(2)


class InstanceProtocolTests(unittest.TestCase):
    def test_both_arms_train_identical_receiver_without_adding_or_changing_state(self):
        p, model = protocol(), Fixture()
        original = {key: value.clone() for key, value in model.state_dict().items()}
        original_parameters = {name: id(value) for name, value in model.named_parameters()}
        expected = {name for name in original_parameters if name.startswith(p.RECEIVER_PREFIXES)}
        selections = []
        for arm in p.ARMS:
            model.train()
            for parameter in model.parameters():
                parameter.grad = torch.ones_like(parameter)
            selected = p.configure_trainable(model, arm)
            selections.append({name: id(value) for name, value in selected.items()})
            self.assertEqual(set(selected), expected)
            self.assertEqual(len(selected), 10)
            self.assertFalse(model.bn.training)
            self.assertTrue(model.refiner.first_layer_enabled)
            self.assertEqual(model.query_instance_arm, arm)
            for name, parameter in model.named_parameters():
                self.assertEqual(parameter.requires_grad, name in expected)
                self.assertIsNone(parameter.grad)
        self.assertEqual(selections[0], selections[1])
        self.assertEqual(original_parameters, {name: id(value) for name, value in model.named_parameters()})
        self.assertEqual(set(original), set(model.state_dict()))
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, original[name], rtol=0, atol=0)
        self.assertFalse(hasattr(model.decoder.decoder.layers[0].cross_attn, 'content_match_head'))

    def test_arm_validation_keeps_g5_runtime_switch_unchanged(self):
        p, model = protocol(), Fixture()
        model.refiner.first_layer_enabled = False
        p.set_arm(model, 'instance')
        self.assertFalse(model.refiner.first_layer_enabled)
        with self.assertRaisesRegex(ValueError, 'arm'):
            p.set_arm(model, 'content')
        model.refiner.heads = nn.ModuleList([nn.Linear(2, 2)])
        with self.assertRaisesRegex(ValueError, 'six'):
            p.set_arm(model, 'control')

    def test_one_decoder_optimizer_group_and_joint_point_one_clipping(self):
        p, model = protocol(), Fixture()
        selected = p.configure_trainable(model, 'instance')
        optimizer = p.optimizer_for(selected)
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertEqual([(g['name'], g['lr'], g['weight_decay']) for g in optimizer.param_groups],
                         [('decoder', 1e-5, 1.25e-4)])
        self.assertEqual({id(value) for value in optimizer.param_groups[0]['params']},
                         {id(value) for value in selected.values()})
        size = sum(parameter.numel() for parameter in selected.values())
        for parameter in selected.values():
            parameter.grad = torch.full_like(parameter, 2.)
        norms = p.clip_groups(selected)
        self.assertEqual(set(norms), {'decoder'})
        self.assertAlmostEqual(norms['decoder'], (4. * size) ** .5, places=5)
        for parameter in selected.values():
            torch.testing.assert_close(parameter.grad,
                torch.full_like(parameter, .2 / ((4. * size) ** .5 + 1e-6)))
        next(iter(selected.values())).grad = None
        with self.assertRaisesRegex(RuntimeError, 'gradient'):
            p.clip_groups(selected)
        with self.assertRaises(ValueError):
            p.optimizer_for(dict(selected, unrelated=nn.Parameter(torch.ones(1))))

    def test_endpoint_requires_raw_model_and_exact_three_epoch_metadata(self):
        p, model = protocol(), Fixture()
        source = {name: value.clone() for name, value in model.state_dict().items()}
        checkpoint = dict(checkpoint_role='query_instance_pair', arm='instance',
            completed_epochs=3, epoch=2, optimizer_updates=1212, skipped_updates=0,
            first_g5_enabled=True, instance_loss_enabled=True, model=source,
            ema={'module': {name: value + 1 for name, value in source.items()}},
            raw_metrics={'coco_eval_bbox': [.3] * 12})
        model.first_sampling_head.weight.data.add_(10)
        self.assertEqual(p.load_experiment_state(model, checkpoint, 'instance'), checkpoint['raw_metrics'])
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, source[name], rtol=0, atol=0)
        for key, value in [('checkpoint_role', 'query_content_match_pair'), ('arm', 'control'),
                           ('completed_epochs', 2), ('epoch', 1), ('optimizer_updates', 1211),
                           ('skipped_updates', 1), ('instance_loss_enabled', False),
                           ('first_g5_enabled', False)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.load_experiment_state(model, dict(checkpoint, **{key: value}), 'instance')
        broken = dict(source)
        broken.pop('first_sampling_head.weight')
        with self.assertRaises(RuntimeError):
            p.load_experiment_state(model, dict(checkpoint, model=broken), 'instance')
        control = dict(checkpoint, arm='control', instance_loss_enabled=False)
        self.assertEqual(p.load_experiment_state(model, control, 'control'), checkpoint['raw_metrics'])

    def test_capture_preserves_three_geometry_stages_and_classification_subgroups(self):
        p = protocol()
        target = dict(image_id=torch.tensor(1), boxes=torch.tensor([[20., 20., 40., 40.]]),
            labels=torch.tensor([0]), orig_size=torch.tensor([100, 100]), area=torch.tensor([400.]))
        loader = SimpleNamespace(targets=[target], input_size_hw=(100, 100))
        matcher = lambda predictions, targets: {'indices': [(torch.tensor([0]), torch.tensor([0]))]}
        capture = p.InstancePairCapture(loader, matcher, initial=False)
        self.assertTrue(hasattr(capture, 'features'), 'paired feature capture is not implemented')
        boxes, logits = torch.tensor([[[.3, .3, .2, .2]]]), torch.tensor([[[2., 0.]]])
        for second in (False, True):
            capture.second = second
            capture.features.early = torch.tensor([[[1., -1.]]])
            capture.features.late = capture.features.early.clone()
            capture.current = dict(pre_boxes=boxes.clone(), first_g5=boxes.clone(),
                locations=torch.zeros(1, 1, 8, 12, 2), selected_indices=torch.tensor([[0]]),
                common={'pred_boxes': boxes.clone(), 'pred_logits': logits.clone()})
            capture.finish(None, (), dict(pred_boxes=boxes.clone(), pred_logits=logits + int(second)))
        template = capture.records[0]
        capture.records = [dict(deepcopy(template), image_id=index) for index in range(548)]
        report, records = capture.result()
        self.assertEqual(len(records), 548)
        self.assertIn('instance minus control', report['comparison'])
        self.assertEqual(set(report['geometry']), {'pre_boxes', 'first_g5', 'final'})
        self.assertIn('gt_class_score', report['classification']['small'])
        self.assertEqual(report['subgroups']['small_baseline_final_good']['matched_pairs'], 548)
        self.assertTrue(report['first_sampling_locations_equal'])
        self.assertEqual(report['representation']['off']['anchor_count'], 548)
        self.assertEqual(report['representation']['on']['anchor_count'], 548)
        self.assertAlmostEqual(report['representation']['on']['consistency_mean'], 0., places=6)
        self.assertIsNone(report['representation']['on']['margin_mean'])

    def test_representation_uses_fixed_reference_teacher_and_eligible_queries(self):
        p = protocol()
        target = dict(image_id=torch.tensor(1), boxes=torch.tensor([[10., 10., 30., 30.],
            [60., 60., 80., 80.]]), labels=torch.tensor([0, 0]),
            orig_size=torch.tensor([100, 100]), area=torch.tensor([400., 400.]))
        loader = SimpleNamespace(targets=[target], input_size_hw=(100, 100))
        indices = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
        capture = p.InstancePairCapture(loader, lambda predictions, targets: {'indices': indices})
        self.assertTrue(hasattr(capture, 'features'), 'paired feature capture is not implemented')
        boxes = torch.tensor([[[.2, .2, .2, .2], [.7, .7, .2, .2]]])
        logits = torch.tensor([[[2., 0.], [2., 0.]]])
        keys = torch.tensor([[[1., -1., 0., 0.], [-1., 1., 0., 0.]]])
        for second in (False, True):
            capture.second = second
            capture.features.early = keys.clone() if second else -keys
            # Deliberately corrupt second-pass teachers and eligibility predictions.
            # They must not alter the shared reference targets or anchor cohort.
            capture.features.late = -keys if second else keys.clone()
            capture.current = dict(pre_boxes=boxes + (.3 if second else 0),
                first_g5=boxes.clone(), locations=torch.zeros(1, 2, 8, 12, 2),
                selected_indices=torch.tensor([[0, 1]]),
                common={'pred_boxes': boxes.clone(), 'pred_logits': logits.clone()})
            output = dict(pred_boxes=boxes + (.3 if second else 0),
                          pred_logits=-logits if second else logits.clone())
            capture.finish(None, (), output)
        representation = capture.records[0]['representation']
        for side in ('off', 'on'):
            self.assertEqual(representation[side]['anchor_count'], 2)
            self.assertEqual(representation[side]['anchors_with_negatives'], 2)
            self.assertEqual(representation[side]['different_slot_count'], 0)
        self.assertAlmostEqual(representation['off']['positive_cosine_sum'], -2., places=6)
        self.assertAlmostEqual(representation['on']['positive_cosine_sum'], 2., places=6)
        self.assertAlmostEqual(representation['on']['margin_sum'], 4., places=6)
        self.assertLess(representation['on']['contrast_sum'], representation['off']['contrast_sum'])
        self.assertIsNone(capture.features.early)
        self.assertIsNone(capture.features.late)


if __name__ == '__main__':
    unittest.main()
