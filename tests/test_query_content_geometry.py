"""Fixed query/GT geometry uses original pixels and never rematches final boxes."""
import importlib
import json
import unittest

import torch


def runner():
    return importlib.import_module('tools.query_content_geometry')


def target(boxes, areas, original=(200, 100)):
    return dict(boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                labels=torch.zeros(len(areas), dtype=torch.long),
                area=torch.tensor(areas, dtype=torch.float32),
                orig_size=torch.tensor(original))


class FixedGeometryTests(unittest.TestCase):
    def test_selected_predictions_keep_noncontiguous_pool_order_and_detach(self):
        logits = torch.arange(10., requires_grad=True).reshape(1, 5, 2)
        boxes_unact = torch.randn(1, 3, 4, requires_grad=True)
        output = dict(enc_logits=logits, boxes_unact=boxes_unact,
                      pool=dict(selected_local=torch.tensor([[4, 1, 3]])))
        result = runner().selected_predictions(output)
        torch.testing.assert_close(result['pred_logits'], logits[:, [4, 1, 3]])
        torch.testing.assert_close(result['pred_boxes'], boxes_unact.sigmoid())
        self.assertFalse(result['pred_logits'].requires_grad)
        self.assertFalse(result['pred_boxes'].requires_grad)

    def test_normalizes_input_xyxy_without_mutating_target(self):
        t = target([[20, 10, 40, 30]], [400])
        before = t['boxes'].clone()
        result = runner().normalized_target(t, (100, 100))
        torch.testing.assert_close(result['boxes'], torch.tensor([[.3, .2, .2, .2]]))
        torch.testing.assert_close(t['boxes'], before)
        self.assertIs(result['labels'], t['labels'])

    def test_non_square_original_size_gives_known_iou_and_four_edge_errors(self):
        t = target([[20, 10, 40, 30]], [800], original=(200, 100))
        coarse = torch.tensor([[.3, .2, .2, .2]])
        # Original GT: [40,10,80,30]; off box shifts x by10 and y by5 pixels.
        off = torch.tensor([[.35, .25, .2, .2]])
        on = coarse.clone()
        record = runner().image_geometry_record(7, t, (100, 100), coarse, off, on,
                                                (torch.tensor([0]), torch.tensor([0])))
        self.assertAlmostEqual(record['off_iou'][0], 450 / 1150, places=6)
        self.assertAlmostEqual(record['on_iou'][0], 1., places=6)
        torch.testing.assert_close(torch.tensor(record['off_edge_abs_px']),
                                   torch.tensor([[10., 5., 10., 5.]]), atol=1e-5, rtol=0)
        self.assertEqual(record['matched_gt_area'], [800.])
        self.assertEqual(record['gt_size_counts'], dict(small=1, medium=0, large=0))

    def test_final_box_swap_cannot_change_fixed_query_gt_correspondence(self):
        t = target([[10, 10, 20, 20], [70, 70, 80, 80]], [100, 100], original=(100, 100))
        coarse = torch.tensor([[.15, .15, .1, .1], [.75, .75, .1, .1]])
        record = runner().image_geometry_record(8, t, (100, 100), coarse, coarse,
            coarse.flip(0), (torch.tensor([0, 1]), torch.tensor([0, 1])))
        self.assertEqual(record['query_indices'], [0, 1])
        self.assertEqual(record['gt_indices'], [0, 1])
        self.assertTrue(all(value > .99999 for value in record['off_iou']))
        self.assertEqual(record['on_iou'], [0., 0.])

    def test_summary_denominators_tolerances_and_original_area_groups(self):
        record = dict(image_id=9, total_gt=5,
                      gt_size_counts=dict(small=3, medium=1, large=1),
                      query_indices=[0, 1, 2, 3], gt_indices=[0, 1, 3, 4],
                      matched_gt_area=[100., 400., 1024., 9216.],
                      coarse_iou=[.2, .8, .4, .9],
                      off_iou=[.49, .6, .8, .4], on_iou=[.51, .6000005, .7, .4],
                      off_edge_abs_px=[[2.] * 4, [1.] * 4, [2.] * 4, [1.] * 4],
                      on_edge_abs_px=[[1.] * 4, [.9995] * 4, [3.] * 4, [1.] * 4])
        result = runner().summarize_geometry([record])
        small = result['groups']['small']
        self.assertEqual((small['total_gt'], small['matched_gt'], small['unmatched_gt']), (3, 2, 1))
        self.assertEqual(small['iou_change']['improved_count'], 1)
        self.assertEqual(small['iou_change']['improved_percent'], 50.)
        self.assertEqual(small['iou_change']['unchanged_count'], 1)
        self.assertEqual(small['mean_edge_change']['improved_count'], 1)
        self.assertEqual(small['mean_edge_change']['unchanged_count'], 1)
        self.assertEqual(small['iou_change_at_least_0_01']['improved_percent'], 50.)
        self.assertEqual(small['threshold_crossings']['0.5']['upward_count'], 1)
        self.assertEqual(result['groups']['medium']['threshold_crossings']['0.75']['downward_count'], 1)
        self.assertEqual(result['coarse_iou_strata']['below_0_5']['small']['matched_gt'], 1)
        self.assertIsNone(result['coarse_iou_strata']['below_0_5']['small']['total_gt'])
        json.dumps(result, allow_nan=False)

    def test_empty_gt_and_empty_groups_use_null_statistics(self):
        t = target([], [])
        boxes = torch.zeros(2, 4)
        record = runner().image_geometry_record(10, t, (100, 100), boxes, boxes, boxes,
            (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)))
        result = runner().summarize_geometry([record])
        group = result['groups']['overall']
        self.assertEqual(group['matched_gt'], 0)
        self.assertIsNone(group['off_iou']['mean'])
        self.assertIsNone(group['iou_change']['improved_percent'])
        self.assertEqual(group['off_edge_mae_px'], [None] * 4)
        json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
