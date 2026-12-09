from types import SimpleNamespace
import unittest
from unittest import mock

import torch

import tools.probe_pre_final_sampling as probe
from tools.probe_pre_final_sampling import ordinary_stage_boxes, stage_group_summary, fixed_pair_small_mask


class PreFinalSamplingProbeTests(unittest.TestCase):
    def test_probe_rejects_invalid_pre_scale_before_touching_cuda(self):
        for scale in (-.2, float('nan'), float('inf')):
            with self.subTest(scale=scale), mock.patch.object(torch.cuda, 'set_device') as set_device:
                with self.assertRaises(ValueError):
                    probe.run(SimpleNamespace(pre_loss_scale=scale), {})
                set_device.assert_not_called()

    def test_observer_stages_exclude_dn_and_match_ordinary_pre_outputs(self):
        pre = torch.arange(16.).reshape(1, 4, 4)
        first = pre+100
        outputs = {'pred_boxes':pre[:, 2:]+200, 'pre_outputs':{'pred_boxes':pre[:, 2:]}}
        observer = SimpleNamespace(events={'pre_boxes':{'boxes':pre, 'num_denoising':2}},
            layers={0:{'boxes':first, 'num_denoising':2}})
        stages = ordinary_stage_boxes(outputs, observer)
        torch.testing.assert_close(stages['pre_boxes'], pre[:, 2:])
        torch.testing.assert_close(stages['first_g5'], first[:, 2:])
        self.assertEqual(stages['final'].shape, (1, 2, 4))

    def test_every_stage_uses_source_final_quality_groups(self):
        source_final = torch.tensor([.9, .4, .6])
        pre = torch.tensor([.2, .8, .3])
        after = torch.tensor([.1, .9, .4])
        result = stage_group_summary(source_final, pre, after, torch.tensor([True, False, True]))
        self.assertAlmostEqual(result['ge_0_75']['delta_iou_mean'], -.1, places=6)
        self.assertAlmostEqual(result['lt_0_5']['delta_iou_mean'], .1, places=6)
        self.assertEqual(result['small']['matched_query_pairs'], 2)
        self.assertEqual(result['small']['improved_fraction'], .5)

    def test_small_mask_uses_matched_annotation_area_and_rejects_misaligned_area(self):
        targets = [{'labels':torch.tensor([0, 1]), 'area':torch.tensor([1024., 20.])}]
        indices = [(torch.tensor([3, 2, 1]), torch.tensor([1, 0, 1]))]
        self.assertEqual(fixed_pair_small_mask(targets, indices).tolist(), [True, False, True])
        targets[0]['area'] = torch.tensor([20.])
        with self.assertRaises(AssertionError):
            fixed_pair_small_mask(targets, indices)


if __name__ == '__main__':
    unittest.main()
