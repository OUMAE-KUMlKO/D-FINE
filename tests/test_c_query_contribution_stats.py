import contextlib
import io
import json
import unittest

import torch
from pycocotools.coco import COCO

try:
    from tools.c_query_contribution_stats import analyze_contributions, _predictions
except ModuleNotFoundError:
    analyze_contributions = None


def make_coco(annotations):
    coco = COCO()
    coco.dataset = {
        'info': {}, 'images': [{'id': 1, 'width': 128, 'height': 128}],
        'categories': [{'id': 0, 'name': 'a'}, {'id': 1, 'name': 'b'}],
        'annotations': [dict(id=i + 1, image_id=1, category_id=category,
                             bbox=box, area=box[2] * box[3], iscrowd=crowd)
                        for i, (category, box, crowd) in enumerate(annotations)],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def make_record(selected, predictions):
    query_boxes = torch.zeros(len(selected), 4)
    logits = torch.zeros(len(selected), 2)
    for query, label, score, box in predictions:
        xyxy = torch.tensor(box, dtype=torch.float32) / 128
        query_boxes[query] = torch.cat(((xyxy[:2] + xyxy[2:]) / 2,
                                        xyxy[2:] - xyxy[:2]))
        logits[query, label] = torch.logit(torch.tensor(score))
    return {
        'pool_ids': torch.tensor([101, 102, 103, 104]),
        'pool_boxes': torch.zeros(4, 4),
        'selected_local': torch.tensor(selected),
        'logits': logits, 'boxes': query_boxes,
        'prediction_query': torch.tensor([x[0] for x in predictions]),
        'prediction': {
            'labels': torch.tensor([x[1] for x in predictions]),
            'scores': torch.tensor([x[2] for x in predictions]),
            'boxes': torch.tensor([x[3] for x in predictions], dtype=torch.float32).reshape(-1, 4),
        },
    }


class QueryContributionStatsTests(unittest.TestCase):
    def test_negative_extent_predictions_preserve_native_evaluation(self):
        from faster_coco_eval import COCO as FasterCOCO
        from faster_coco_eval.utils.pytorch import FasterCocoEvaluator
        coco = make_coco([(0, [0, 0, 10, 10], 0)])
        record = make_record([0, 1], [
            (0, 0, .9, [0, 0, 10, 10]),
            (1, 0, .0625, [803.355224609375, 186.42300415039062,
                           802.0750732421875, 200.0572052001953]),
        ])
        native_rows = FasterCocoEvaluator.prepare_for_coco_detection(None, {1: record['prediction']})
        actual_rows = _predictions({1: record}, {1: {101: 'retained', 102: 'retained'}})
        self.assertLess(native_rows[1]['bbox'][2], 0)
        self.assertEqual(actual_rows[1]['bbox'], native_rows[1]['bbox'])
        report = self.analyze(coco, record, record)
        with contextlib.redirect_stdout(io.StringIO()):
            native_gt = FasterCOCO()
            native_gt.dataset = coco.dataset
            native_gt.createIndex()
            native = FasterCocoEvaluator(native_gt, ['bbox'])
            native.update({1: record['prediction']})
            native.synchronize_between_processes()
            native.accumulate()
            native.summarize()
        self.assertEqual(report['cases']['on']['metrics12'], native.coco_eval['bbox'].stats.tolist())
        self.assertEqual(report['cases']['on']['negative_extent_predictions'], 1)

    def test_pixel_xywh_keeps_native_tensor_subtraction_precision(self):
        from faster_coco_eval.utils.pytorch import FasterCocoEvaluator
        record = make_record([0], [(0, 0, .9, [123.4567, 15.1234, 1947.1234, 1080.9876])])
        native = FasterCocoEvaluator.prepare_for_coco_detection(None, {1: record['prediction']})
        actual = _predictions({1: record}, {1: {101: 'retained'}})
        coords = record['prediction']['boxes'][0].tolist()
        self.assertNotEqual(coords[2] - coords[0], native[0]['bbox'][2])
        self.assertEqual(actual[0]['bbox'], native[0]['bbox'])

    def analyze(self, coco, on, off):
        self.assertIsNotNone(analyze_contributions, 'Contribution analysis is not implemented')
        report = analyze_contributions(coco, {1: on}, {1: off})
        json.dumps(report, allow_nan=False)
        self.assertEqual(len(report['cases']['on']['metrics12']), 12)
        return report

    def test_identity_groups_duplicate_and_retained_takeover(self):
        coco = make_coco([(0, [0, 0, 10, 10], 0), (0, [40, 0, 10, 10], 0),
                          (0, [80, 0, 10, 10], 0)])
        on = make_record([3, 0, 2], [(0, 0, .99, [80, 0, 90, 10]),
                                    (1, 0, .98, [0, 0, 10, 10]),
                                    (2, 0, .80, [80, 0, 90, 10])])
        off = make_record([0, 1, 2], [(0, 0, .98, [0, 0, 10, 10]),
                                     (1, 0, .97, [40, 0, 50, 10]),
                                     (2, 0, .80, [0, 70, 10, 80])])
        report = self.analyze(coco, on, off)
        self.assertEqual(report['cases']['on']['candidate_counts'], {'retained': 2, 'added': 1})
        stats = report['cases']['on']['at_iou']['0.5']['small']
        self.assertEqual((stats['tp'], stats['fp']), (2, 1))
        self.assertEqual(stats['by_group']['added']['tp'], 1)
        self.assertEqual(stats['fp_reasons']['duplicate'], 1)
        delta = report['comparison']['at_iou']['0.5']['small']
        self.assertEqual((delta['gained'], delta['lost'], delta['common']), (1, 1, 1))
        self.assertEqual(delta['gained_by_on_group']['added'], 1)
        self.assertEqual(delta['lost_by_off_group']['removed'], 1)
        removal = report['output_removal']['on_without_added']['at_iou']['0.5']['small']
        self.assertEqual(removal['lost'], 0, 'retained prediction should take over the same GT')
        self.assertGreater(report['retained_candidate_changes']['mean_abs_box_delta_normalized'], 0)

    def test_empty_retained_predictions_and_strict_small_area(self):
        coco = make_coco([(0, [0, 0, 32, 32], 0), (0, [60, 0, 10, 10], 0)])
        on = make_record([1], [(0, 0, .9, [60, 0, 70, 10])])
        off = make_record([0], [(0, 0, .9, [0, 0, 32, 32])])
        report = self.analyze(coco, on, off)
        self.assertEqual(report['cases']['off']['at_iou']['0.5']['small']['tp'], 0)
        self.assertEqual(report['cases']['off']['at_iou']['0.5']['all']['tp'], 1)
        self.assertEqual(report['output_removal']['on_without_added']['at_iou']['0.5']['small']['lost'], 1)
        self.assertEqual(report['output_removal']['off_without_removed']['at_iou']['0.5']['all']['lost'], 1)
        self.assertEqual(report['retained_candidate_changes']['count'], 0)

    def test_wrong_class_localization_background_and_crowd_ignore(self):
        coco = make_coco([(0, [0, 0, 20, 20], 0), (0, [50, 50, 20, 20], 1)])
        record = make_record([0, 1, 2, 3], [
            (0, 1, .99, [0, 0, 20, 20]),
            (1, 0, .98, [0, 0, 8, 20]),
            (2, 0, .97, [90, 90, 100, 100]),
            (3, 0, .96, [50, 50, 70, 70]),
        ])
        report = self.analyze(coco, record, record)
        stats = report['cases']['on']['at_iou']['0.5']['all']
        self.assertEqual((stats['tp'], stats['fp'], stats['ignored']), (0, 3, 1))
        self.assertEqual(stats['fp_reasons'], {
            'duplicate': 0, 'wrong_class': 1, 'localization': 1, 'background_or_unassigned': 1})
        self.assertEqual(report['comparison']['at_iou']['0.5']['all']['gained'], 0)
        self.assertEqual(report['retained_candidate_changes']['mean_abs_class_probability_delta'], 0)


if __name__ == '__main__':
    unittest.main()
