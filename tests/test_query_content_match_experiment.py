"""The content pair changes point weights while keeping a matched receiver scope."""
import importlib
from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch
from torch import nn


def protocol():
    name = 'tools.query_content_match_experiment'
    assert importlib.util.find_spec(name) is not None, 'content pair protocol is not implemented'
    return importlib.import_module(name)


class Fixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.decoder = nn.Module()
        layer = nn.Module()
        for name in ('gateway', 'linear1', 'linear2', 'norm3', 'self_attn', 'norm1'):
            setattr(layer, name, nn.Linear(2, 2))
        layer.cross_attn = nn.Module()
        layer.cross_attn.sampling_offsets = nn.Linear(2, 2)
        layer.cross_attn.attention_weights = nn.Linear(2, 2)
        layer.cross_attn.content_match_head = nn.Module()
        layer.cross_attn.content_match_head.bilinear = nn.Parameter(torch.zeros(8, 32, 32))
        self.decoder.decoder.layers = nn.ModuleList([layer, nn.Linear(2, 2)])
        self.first_sampling_head = nn.Linear(2, 2)
        self.refiner = nn.Module()
        self.refiner.heads = nn.ModuleList([nn.Linear(2, 2) for _ in range(6)])
        self.bn = nn.BatchNorm1d(2)


class ContentProtocolTests(unittest.TestCase):
    def test_receiver_scope_is_identical_and_only_content_arm_trains_the_head(self):
        p, model = protocol(), Fixture()
        original = {key: value.clone() for key, value in model.state_dict().items()}
        expected = {p.DECODER_PREFIX + name + '.' + key
                    for name in ('gateway', 'linear1', 'linear2', 'norm3')
                    for key in ('weight', 'bias')}
        control = p.configure_trainable(model, 'control')
        self.assertEqual(set(control), expected)
        self.assertFalse(model.decoder.decoder.layers[0].cross_attn.content_match_enabled)
        content = p.configure_trainable(model, 'content')
        self.assertEqual(set(content), expected | set(p.HEAD_SHAPES))
        self.assertTrue(model.decoder.decoder.layers[0].cross_attn.content_match_enabled)
        self.assertTrue(model.refiner.first_layer_enabled)
        self.assertFalse(model.bn.training)
        for key, parameter in model.named_parameters():
            self.assertEqual(parameter.requires_grad, key in content)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, original[key], rtol=0, atol=0)

    def test_groups_are_disjoint_and_head_cannot_change_receiver_clipping(self):
        p, model = protocol(), Fixture()
        selected = p.configure_trainable(model, 'content')
        groups = p.parameter_groups(selected)
        self.assertEqual(set(groups), {'decoder', 'content'})
        self.assertFalse({id(v) for v in groups['decoder']} & {id(v) for v in groups['content']})
        self.assertEqual(sum(len(group) for group in groups.values()), len(selected))
        for name, parameter in selected.items():
            parameter.grad = torch.full_like(parameter, 10000. if name in p.HEAD_SHAPES else 2.)
        norms = p.clip_groups(selected)
        self.assertAlmostEqual(norms['decoder'], 96. ** .5, places=5)
        for parameter in groups['decoder']:
            torch.testing.assert_close(parameter.grad, torch.full_like(parameter, .2 / (96. ** .5 + 1e-6)))
        optimizer = p.optimizer_for(selected)
        self.assertEqual([(g['name'], g['lr'], g['weight_decay']) for g in optimizer.param_groups],
                         [('decoder', 1e-5, 1.25e-4), ('content', 1e-4, 1.25e-4)])

    def test_source_restore_allows_only_the_zero_initialized_bilinear_tensor(self):
        p, model = protocol(), Fixture()
        source = {key: value.clone() for key, value in model.state_dict().items()
                  if not key.startswith(p.HEAD_PREFIX)}
        model.first_sampling_head.weight.data.add_(10)
        self.assertEqual(set(p.load_source_state(model, source)), set(p.HEAD_SHAPES))
        for key, value in source.items():
            torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
        missing = dict(source)
        missing.pop('first_sampling_head.weight')
        with self.assertRaisesRegex(ValueError, 'Only'):
            p.load_source_state(model, missing)
        model.decoder.decoder.layers[0].cross_attn.content_match_head.bilinear.data.fill_(1)
        with self.assertRaisesRegex(ValueError, 'zero'):
            p.load_source_state(model, source)

    def test_endpoint_requires_exact_arm_and_three_epoch_update_metadata(self):
        p, model = protocol(), Fixture()
        checkpoint = dict(checkpoint_role='query_content_match_pair', arm='content',
            completed_epochs=3, epoch=2, optimizer_updates=1212, skipped_updates=0,
            first_g5_enabled=True, content_match_enabled=True, model=model.state_dict(),
            raw_metrics={'coco_eval_bbox': [.3] * 12})
        self.assertEqual(p.load_experiment_state(model, checkpoint, 'content'), checkpoint['raw_metrics'])
        self.assertTrue(model.decoder.decoder.layers[0].cross_attn.content_match_enabled)
        for key, value in [('arm', 'control'), ('completed_epochs', 2), ('epoch', 1),
                           ('optimizer_updates', 1211), ('skipped_updates', 1),
                           ('content_match_enabled', False), ('first_g5_enabled', False)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.load_experiment_state(model, dict(checkpoint, **{key: value}), 'content')


class ContentCaptureTests(unittest.TestCase):
    def make(self, initial):
        target = dict(image_id=torch.tensor(1), boxes=torch.tensor([[20., 20., 40., 40.]]),
            labels=torch.tensor([0]), orig_size=torch.tensor([100, 100]), area=torch.tensor([400.]))
        loader = SimpleNamespace(targets=[target], input_size_hw=(100, 100))
        matcher = lambda predictions, targets: {'indices': [(torch.tensor([0]), torch.tensor([0]))]}
        return protocol().ContentPairCapture(loader, matcher, initial=initial)

    def finish(self, capture, changed=None):
        boxes = torch.tensor([[[.3, .3, .2, .2], [.7, .7, .1, .1]]])
        logits = torch.tensor([[[2., 0.], [1., 0.]]])
        current = dict(pre_boxes=boxes.clone(), first_g5=boxes.clone(),
                       locations=torch.zeros(1, 2, 8, 12, 2), selected_indices=torch.tensor([[0, 1]]),
                       common={'pred_boxes': boxes.clone(), 'pred_logits': logits.clone()})
        output = dict(pred_boxes=boxes.clone(), pred_logits=logits.clone())
        for key in changed or ():
            if key in output:
                output[key] += .1
            elif key == 'coarse':
                current['common']['pred_boxes'] += .1
            else:
                current[key] += .1
        capture.current = current
        capture.finish(None, (), output)

    def test_initial_pair_requires_exact_pre_g5_final_predictions(self):
        for changed in (None, 'pre_boxes', 'first_g5', 'pred_boxes', 'pred_logits'):
            with self.subTest(changed=changed):
                capture = self.make(initial=True)
                self.finish(capture)
                capture.second = True
                if changed is None:
                    self.finish(capture)
                    self.assertEqual(len(capture.records), 1)
                else:
                    with self.assertRaisesRegex(ValueError, 'initial'):
                        self.finish(capture, [changed])

    def test_final_pair_allows_receiver_changes_and_records_classification(self):
        capture = self.make(initial=False)
        self.finish(capture)
        capture.second = True
        self.finish(capture, ['pre_boxes', 'first_g5', 'pred_boxes', 'pred_logits'])
        row = capture.records[0]
        self.assertEqual(set(row['stages']), {'pre_boxes', 'first_g5', 'final'})
        self.assertGreater(row['classification']['on']['gt_class_score'][0],
                           row['classification']['off']['gt_class_score'][0])
        self.assertEqual(row['classification']['on']['gt_class_rank'], [1])
        self.assertEqual(row['classification']['on']['top1_correct'], [True])

    def test_sampling_locations_and_c_remain_exact_at_final_endpoint(self):
        for changed in ('locations', 'coarse'):
            with self.subTest(changed=changed):
                capture = self.make(initial=False)
                self.finish(capture)
                capture.second = True
                with self.assertRaises(ValueError):
                    self.finish(capture, [changed])
        capture = self.make(initial=False)
        locations = torch.zeros(1, 2, 8, 12, 2)
        capture.observe('first_attention', {'locations': locations})
        self.assertTrue(torch.equal(capture.current['locations'], locations))

    def test_result_stratifies_small_coarse_pairs_and_baseline_good_class_flips(self):
        capture = self.make(initial=False)
        self.finish(capture)
        capture.second = True
        self.finish(capture)
        template = capture.records[0]
        cases = [(400., .2, .6, .7, True, True), (400., .3, .6, .4, True, False),
                 (400., .5, .6, .6, True, True), (400., .75, .6, .7, True, True),
                 (400., .8, .4, .6, True, True), (2000., .8, .8, .9, True, True)]
        capture.records = []
        for index in range(548):
            area, coarse, before, after, off_correct, on_correct = (
                cases[index] if index < len(cases) else (2000., .8, .1, .1, False, False))
            row = deepcopy(template)
            row['image_id'] = index
            row['stages']['final'].update(matched_gt_area=[area], coarse_iou=[coarse],
                                          off_iou=[before], on_iou=[after])
            for side, correct in (('off', off_correct), ('on', on_correct)):
                row['classification'][side]['top1_correct'] = [correct]
            capture.records.append(row)
        report, records = capture.result()
        self.assertEqual(len(records), 548)
        self.assertTrue(report['first_sampling_locations_equal'])
        self.assertIn('subgroups', report)
        groups = report['subgroups']
        lower = groups['small_coarse_below_0_3']
        self.assertEqual(lower['matched_pairs'], 1)
        self.assertAlmostEqual(lower['final_iou']['delta_mean'], .1)
        self.assertEqual(lower['final_iou']['improved_fraction'], 1.)
        middle = groups['small_coarse_0_3_to_0_5']
        self.assertEqual(middle['final_iou']['worsened_fraction'], 1.)
        self.assertEqual(middle['classification']['top1_correct']['delta_mean'], -1.)
        self.assertEqual(groups['small_coarse_0_5_to_0_75']['matched_pairs'], 1)
        self.assertEqual(groups['small_coarse_at_least_0_75']['matched_pairs'], 2)
        self.assertEqual(groups['baseline_final_good']['matched_pairs'], 5)
        good = groups['small_baseline_final_good']
        self.assertEqual(good['matched_pairs'], 4)
        self.assertEqual(good['good_class_flip_count'], 1)
        self.assertIn('gt_class_rank', good['classification'])


if __name__ == '__main__':
    unittest.main()
