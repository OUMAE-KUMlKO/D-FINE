"""Three-way geometry keeps one assignment and source-defined strata."""
from copy import deepcopy
import importlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch


class PreReferenceGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = importlib.import_module('tools.diagnose_pre_reference_grad')

    def test_only_existing_projection_may_differ(self):
        key = self.module.HEAD_WEIGHT
        source = {key: torch.zeros(48, 384), 'base': torch.ones(2)}
        checkpoint = dict(checkpoint_role='pre_reference_gradient_sampling_frozen_base_training',
            epoch=0, completed_epochs=1, source_epoch=83, trainable_keys=[key],
            source_checkpoint='/tmp/source.pth', pre_reference_grad=True,
            raw_metrics={'coco_eval_bbox':[.3]*12}, model=deepcopy(source))
        checkpoint['model'][key].add_(.01)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'arm.pth'
            torch.save(checkpoint, path)
            weight, audit = self.module.load_arm(path, source, '/tmp/source.pth', True)
            torch.testing.assert_close(weight, checkpoint['model'][key], rtol=0, atol=0)
            self.assertTrue(audit['all_non_we_tensors_equal_source'])
            checkpoint['model']['base'].add_(1)
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, 'base'):
                self.module.load_arm(path, source, '/tmp/source.pth', True)

    def test_strata_use_source_final_iou_even_for_b_minus_a(self):
        geometry = dict(image_id=1, total_gt=3, gt_size_counts={'small':2,'medium':1,'large':0},
            query_indices=[0,1,2], gt_indices=[0,1,2], matched_gt_area=[100.,100.,2000.],
            coarse_iou=[.2,.4,.6], off_iou=[.6,.8,.6], on_iou=[.7,.9,.65],
            off_edge_abs_px=[[2.]*4]*3, on_edge_abs_px=[[1.]*4]*3)
        records = [dict(image_id=1, source_final_iou=[.4,.6,.9],
            comparisons={'b_minus_a':{'stages':{stage:deepcopy(geometry) for stage in self.module.STAGES}}})]
        report = self.module.summarize_comparison(records, 'b_minus_a')
        strata = report['final']['source_final_iou_strata']
        self.assertEqual(strata['overall']['lt_0_5']['matched_gt'], 1)
        self.assertEqual(strata['small']['0_5_to_0_75']['matched_gt'], 1)
        self.assertEqual(strata['small']['ge_0_75']['matched_gt'], 0)
        self.assertAlmostEqual(strata['overall']['lt_0_5']['iou_delta']['mean'], .1)
        self.assertEqual(report['final']['groups']['small']['matched_gt'], 2)

    def test_padding_dedup_retains_first_rank_occurrence(self):
        gathered = [{'records':[{'image_id':2,'value':'canonical'}]},
                    {'records':[{'image_id':1,'value':'other'}, {'image_id':2,'value':'padding'}]}]
        ordered, observed = self.module.canonical_records(gathered)
        self.assertEqual(observed, 3)
        self.assertEqual([r['image_id'] for r in ordered], [1,2])
        self.assertEqual(ordered[1]['value'], 'canonical')

    def test_real_triplet_reuses_one_assignment_and_source_inputs(self):
        from tests.test_second_boundary_sampling import SecondBoundarySamplingTest
        from src.zoo.dfine.matcher import HungarianMatcher
        model = SecondBoundarySamplingTest().make_model(second=False).eval().requires_grad_(False)
        weight = model.first_sampling_head.projection.weight.detach().clone()
        weights = {'source':weight, 'a':weight+.001, 'b':weight-.001}
        images = torch.randn(1, 16, 160, 192)
        targets = [dict(image_id=torch.tensor(7), labels=torch.tensor([0,1]),
            boxes=torch.tensor([[40.,50.,55.,66.],[90.,100.,145.,150.]]),
            area=torch.tensor([240.,2750.]), orig_size=torch.tensor([192,160]))]
        loader = SimpleNamespace(input_size_hw=(160,192))
        matcher = HungarianMatcher(weight_dict={'cost_class':2,'cost_bbox':5,'cost_giou':2})
        with self.module.observe_model(model, loader, matcher) as capture:
            records, checks = self.module.triplet_batch(model, capture, images, targets, weights)
            self.assertTrue(all(checks.values()))
            self.assertEqual(capture.matcher_calls, 1)
        record = records[0]
        reference = record['comparisons']['a_minus_source']['stages']['final']
        self.assertEqual(record['source_final_iou'], reference['off_iou'])
        for comparison in record['comparisons'].values():
            for stage in comparison['stages'].values():
                self.assertEqual(stage['query_indices'], reference['query_indices'])
                self.assertEqual(stage['gt_indices'], reference['gt_indices'])


if __name__ == '__main__':
    unittest.main()
