"""Fixed-pair geometry and classification for the source/best/last sampler."""
from copy import deepcopy
import importlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch


class FinalSamplingDiagnosticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = importlib.import_module('tools.diagnose_final_sampling_long')

    def test_raw_checkpoint_requires_exact_frozen_state_and_expected_epoch(self):
        key = self.module.HEAD_WEIGHT
        source = {key:torch.zeros(48,384), 'base':torch.ones(2)}
        checkpoint = dict(checkpoint_role='final_box_sampling_frozen_base_long_training',
            epoch=5, completed_epochs=6, source_epoch=83, objective='final_boxes',
            pre_reference_grad=False, trainable_keys=[key], source_checkpoint='/tmp/source.pth',
            raw_metrics={'coco_eval_bbox':[.3]*12}, model=deepcopy(source))
        checkpoint['model'][key].add_(.01)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'best.pth'
            torch.save(checkpoint,path)
            weight,audit = self.module.load_raw(path,source,'/tmp/source.pth',5)
            torch.testing.assert_close(weight,checkpoint['model'][key],rtol=0,atol=0)
            self.assertTrue(audit['all_non_we_tensors_equal_source'])
            with self.assertRaisesRegex(ValueError,'epoch'):
                self.module.load_raw(path,source,'/tmp/source.pth',39)
            checkpoint['model']['base'].add_(1)
            torch.save(checkpoint,path)
            with self.assertRaisesRegex(ValueError,'base'):
                self.module.load_raw(path,source,'/tmp/source.pth',5)

    def test_class_score_rank_uses_same_class_all_queries_and_stable_query_ties(self):
        logits = torch.tensor([[0.,2.],[0.,1.],[2.,0.],[0.,0.]])
        result = self.module.classification_record(logits,torch.tensor([0,1]),
            (torch.tensor([1,0]),torch.tensor([0,1])))
        self.assertEqual(result['gt_class_rank'],[3,1])
        self.assertEqual(result['top1_correct'],[False,True])
        self.assertEqual(result['gt_labels'],[0,1])
        self.assertAlmostEqual(result['gt_class_score'][0],.5)

    def test_summary_uses_source_final_strata_and_conditional_disagreement(self):
        geometry = dict(off_iou=[.45,.7],on_iou=[.5,.65],matched_gt_area=[100.,100.])
        classification = {'source':dict(gt_class_score=[.6,.8],gt_class_rank=[2,1],top1_correct=[True,True]),
                          'best':dict(gt_class_score=[.5,.9],gt_class_rank=[3,1],top1_correct=[False,True])}
        records = [dict(source_final_iou=[.45,.8],classification=classification,
            comparisons={'best_minus_source':{'stages':{'final':geometry}}})]
        summary = self.module.summarize_classification(records,'best_minus_source')
        group = summary['groups']['small']
        self.assertEqual(group['matched_pairs'],2)
        self.assertEqual(group['iou_improved_score_decreased']['percent_of_all_pairs'],50.)
        self.assertEqual(group['iou_improved_score_decreased']['percent_of_iou_improved'],100.)
        self.assertEqual(group['on_top1_correct_percent'],50.)
        self.assertEqual(summary['source_final_iou_strata']['small']['ge_0_75']['matched_pairs'],1)

    def test_real_triplet_has_one_assignment_for_geometry_and_classification(self):
        from tests.test_second_boundary_sampling import SecondBoundarySamplingTest
        from src.zoo.dfine.matcher import HungarianMatcher
        model = SecondBoundarySamplingTest().make_model(second=False).eval().requires_grad_(False)
        weight = model.first_sampling_head.projection.weight.detach().clone()
        weights = {'source':weight,'best':weight+.001,'last':weight-.001}
        images = torch.randn(1,16,160,192)
        targets = [dict(image_id=torch.tensor(7),labels=torch.tensor([0,1]),
            boxes=torch.tensor([[40.,50.,55.,66.],[90.,100.,145.,150.]]),
            area=torch.tensor([240.,2750.]),orig_size=torch.tensor([192,160]))]
        loader = SimpleNamespace(input_size_hw=(160,192))
        matcher = HungarianMatcher(weight_dict={'cost_class':2,'cost_bbox':5,'cost_giou':2})
        with self.module.observe_model(model,loader,matcher) as capture:
            records,checks = self.module.triplet_batch(model,capture,images,targets,weights)
            self.assertTrue(all(checks.values()))
            self.assertEqual(capture.matcher_calls,1)
        record = records[0]
        reference = record['comparisons']['best_minus_source']['stages']['final']
        self.assertEqual(record['source_final_iou'],reference['off_iou'])
        for comparison in record['comparisons'].values():
            for stage in comparison['stages'].values():
                self.assertEqual(stage['query_indices'],reference['query_indices'])
                self.assertEqual(stage['gt_indices'],reference['gt_indices'])
        for state in record['classification'].values():
            self.assertEqual(len(state['gt_class_score']),len(reference['gt_indices']))
            self.assertEqual(state['gt_labels'],[targets[0]['labels'][i].item() for i in reference['gt_indices']])


if __name__ == '__main__':
    unittest.main()
