"""Small, class-free examples for the fixed-C selection diagnosis."""

import unittest

import torch

from tools.diagnose_boundary_score import (
    aggregate_records, image_statistics, original_top300, RetainedSoftOverride,
)


class BoundaryScoreDiagnosisTest(unittest.TestCase):
    def setUp(self):
        self.gt = torch.tensor([[.25, .5, .25, .5], [.5, .5, .25, .5], [.85, .5, .1, .1]])
        self.boxes = torch.stack((self.gt[0], self.gt[0],
                                  torch.tensor([.375, .5, .5, .5]), self.gt[2]))
        self.area = torch.tensor([400., 1600., 100.])
        self.base = torch.tensor([[4.], [3.], [2.], [1.]])
        self.enhanced = torch.tensor([[1.], [2.], [4.], [3.]])
        self.selected = torch.tensor([2, 3])

    def record(self, **updates):
        arguments = dict(boxes=self.boxes, base_logits=self.base, logits=self.enhanced,
                         selected=self.selected, gt_boxes=self.gt, gt_area=self.area, num_queries=2)
        arguments.update(updates)
        return image_statistics(**arguments)

    def test_union_coverage_and_nearest_gt_duplicates_have_distinct_definitions(self):
        record = self.record()
        half = record['coverage']['0.50']
        self.assertEqual(half['all'], dict(gt_total=3, original=1, selected=3, pool=3,
                                            gained=2, lost=0, net=2))
        self.assertEqual(half['small'], dict(gt_total=2, original=1, selected=2, pool=2,
                                              gained=1, lost=0, net=1))
        strict = record['coverage']['0.75']['all']
        self.assertEqual((strict['original'], strict['selected'], strict['gained'], strict['lost']), (1, 1, 1, 1))
        cohorts = record['cohorts']
        self.assertEqual(cohorts['original_top300']['thresholds']['0.50'],
                         dict(hit_candidates=2, nearest_hit_gt=1, duplicates=1))
        self.assertEqual(cohorts['pool1200']['thresholds']['0.50'],
                         dict(hit_candidates=4, nearest_hit_gt=2, duplicates=2))
        self.assertEqual(cohorts['incoming']['best_gt_iou']['mean'], .75)
        self.assertEqual(cohorts['outgoing']['thresholds']['0.50']['duplicates'], 1)
        self.assertEqual(record['replacement_count'], 2)

    def test_score_residuals_and_cutoff_gaps_use_the_ranking_score(self):
        scores = self.record()['scores']
        self.assertEqual(scores['selection_score_residual']['count'], 4)
        self.assertEqual(scores['selection_score_residual']['mean'], 0.)
        self.assertEqual(scores['selection_score_residual']['mean_abs'], 2.)
        self.assertAlmostEqual(scores['selection_score_residual']['std'], 4.5 ** .5)
        self.assertEqual(scores['base_top300_gap'], 1.)
        self.assertEqual(scores['enhanced_top300_gap'], 1.)

    def test_empty_gt_and_no_replacements_are_valid(self):
        record = self.record(gt_boxes=self.gt[:0], gt_area=self.area[:0], selected=torch.tensor([0, 1]))
        self.assertEqual(record['replacement_count'], 0)
        self.assertEqual(record['cohorts']['incoming']['count'], 0)
        self.assertIsNone(record['cohorts']['incoming']['best_gt_iou']['mean'])
        self.assertEqual(record['cohorts']['original_top300']['best_gt_iou']['mean'], 0.)
        self.assertTrue(all(value == 0 for value in record['coverage']['0.50']['all'].values()))
        self.assertIsNone(aggregate_records([record])['coverage']['0.50']['all']['original_recall'])

    def test_selected_indices_must_be_unique_and_in_range(self):
        for selected in (torch.tensor([2, 2]), torch.tensor([2, 4]), torch.tensor([-1, 2])):
            with self.assertRaises(RuntimeError):
                self.record(selected=selected)

    def test_aggregation_sums_gt_coverage_and_weights_iou_by_candidates(self):
        first = self.record()
        second = self.record(selected=torch.tensor([0, 3]))
        aggregate = aggregate_records([first, second])
        self.assertEqual(aggregate['images'], 2)
        self.assertEqual(aggregate['replacement_count']['sum'], 3.)
        self.assertEqual(aggregate['replacement_count']['histogram'], {'1': 1, '2': 1})
        self.assertEqual(aggregate['coverage']['0.50']['all']['gained'], 3)
        self.assertAlmostEqual(aggregate['coverage']['0.50']['all']['selected_recall'], 5 / 6)
        self.assertAlmostEqual(aggregate['cohorts']['incoming']['best_gt_iou']['mean'], 2.5 / 3)

    def test_original_override_changes_only_indices_and_detached_gathers(self):
        memory = torch.randn(1, 4, 3, requires_grad=True)
        coarse = torch.randn(1, 4, 4, requires_grad=True)
        pool = dict(memory=memory, coarse_unact=coarse, selected_local=torch.tensor([[2, 3]]),
                    logits=self.enhanced[None])
        output = dict(pool=pool, content=memory[:, 2:], boxes_unact=coarse[:, 2:],
                      enc_logits=pool['logits'], enc_boxes=coarse.sigmoid())
        replaced = original_top300(output, num_queries=2)
        torch.testing.assert_close(replaced['pool']['selected_local'], torch.tensor([[0, 1]]))
        torch.testing.assert_close(replaced['content'], memory[:, :2], rtol=0, atol=0)
        torch.testing.assert_close(replaced['boxes_unact'], coarse[:, :2], rtol=0, atol=0)
        self.assertFalse(replaced['content'].requires_grad)
        self.assertFalse(replaced['boxes_unact'].requires_grad)
        self.assertIs(replaced['enc_logits'], output['enc_logits'])
        self.assertIs(replaced['enc_boxes'], output['enc_boxes'])
        torch.testing.assert_close(output['pool']['selected_local'], torch.tensor([[2, 3]]))

    def test_previous_selection_coverage_and_penalty_counts_are_separate_from_native(self):
        record = self.record(selected=torch.tensor([0, 3]), previous_selected=torch.tensor([0, 2]),
                             penalty=torch.tensor([0., 0., .5, 0.]))
        comparison = record['coverage_against_previous']
        self.assertEqual(comparison['0.50']['all'], dict(gt_total=3, previous=2, selected=2,
                                                        gained=1, lost=1, net=0))
        self.assertEqual(comparison['0.50']['small'], dict(gt_total=2, previous=1, selected=2,
                                                          gained=1, lost=0, net=1))
        self.assertEqual(comparison['0.75']['all']['net'], 1)
        self.assertEqual(record['changed_count'], 1)
        self.assertEqual(record['penalty_count'], 1)
        self.assertEqual(record['trusted_anchor_count'], 1)
        self.assertTrue(record['trusted_anchors_preserved'])
        self.assertEqual(record['coverage']['0.50']['all']['net'], 1)
        combined = aggregate_records([record, record])
        self.assertEqual(combined['coverage_against_previous']['0.50']['all']['gained'], 2)
        self.assertEqual(combined['changed_count']['sum'], 2)
        self.assertEqual(combined['penalty_count']['sum'], 2)
        self.assertEqual(combined['trusted_anchor_count'], 2)
        self.assertTrue(combined['trusted_anchors_preserved'])

    def test_previous_diagnostics_handle_empty_gt_and_reject_missing_anchors(self):
        record = self.record(gt_boxes=self.gt[:0], gt_area=self.area[:0], selected=torch.tensor([0, 3]),
                             previous_selected=torch.tensor([0, 2]), penalty=torch.zeros(4))
        self.assertEqual(record['coverage_against_previous']['0.50']['all']['net'], 0)
        self.assertEqual(record['penalty_count'], 0)
        with self.assertRaisesRegex(RuntimeError, 'anchor'):
            self.record(selected=torch.tensor([2, 3]), previous_selected=torch.tensor([0, 2]),
                        penalty=torch.zeros(4))
        with self.assertRaisesRegex(RuntimeError, 'penalty'):
            self.record(previous_selected=self.selected, penalty=torch.tensor([0., -1., 0., 0.]))

    def test_retained_override_preserves_encoder_logits_and_times_only_the_selector(self):
        memory = torch.randn(1, 4, 3, requires_grad=True)
        coarse = torch.randn(1, 4, 4, requires_grad=True)
        boxes = torch.stack((self.gt[0], self.gt[1], self.gt[0], self.gt[2]))[None]
        logits = torch.tensor([[[4.], [2.8], [3.], [2.7]]], requires_grad=True)
        pool = dict(memory=memory, coarse_unact=coarse, boxes=boxes, logits=logits,
                    selected_local=torch.tensor([[0, 2]]))
        output = dict(pool=pool, content=memory[:, [0, 2]], boxes_unact=coarse[:, [0, 2]],
                      enc_logits=logits, enc_boxes=boxes)
        override = RetainedSoftOverride(strength=.5, iou_threshold=.8, num_queries=2)
        with torch.no_grad():
            result = override(None, (), output)
        torch.testing.assert_close(result['pool']['selected_local'], torch.tensor([[0, 1]]))
        torch.testing.assert_close(result['pool']['previous_selected'], torch.tensor([[0, 2]]))
        self.assertIs(result['enc_logits'], logits)
        self.assertIs(result['enc_boxes'], boxes)
        self.assertIs(result['pool']['logits'], logits)
        torch.testing.assert_close(result['content'], memory[:, :2])
        torch.testing.assert_close(result['boxes_unact'], coarse[:, :2])
        self.assertFalse(result['content'].requires_grad)
        self.assertFalse(result['boxes_unact'].requires_grad)
        torch.testing.assert_close(output['pool']['selected_local'], torch.tensor([[0, 2]]))
        timing = override.timing()
        self.assertEqual(timing['batches'], 1)
        self.assertGreaterEqual(timing['mean_batch_ms'], 0.)
        self.assertGreaterEqual(timing['p95_batch_ms'], 0.)

    def test_representative_statistics_report_native_anchor_losses_truthfully(self):
        record = self.record(selected=torch.tensor([2, 3]), previous_selected=torch.tensor([2, 0]),
                             penalty=torch.tensor([.5, 0., 0., 0.]), preserve_native_anchors=False,
                             representative_indices=torch.tensor([2]))
        self.assertFalse(record['trusted_anchors_preserved'])
        self.assertEqual(record['native_retained_anchor_loss_count'], 1)
        self.assertEqual(record['representative_indices'], [2])
        self.assertTrue(record['representatives_preserved'])
        combined = aggregate_records([record, record])
        self.assertFalse(combined['trusted_anchors_preserved'])
        self.assertEqual(combined['native_retained_anchor_loss_count'], 2)
        self.assertEqual(combined['representative_count'], 2)
        self.assertTrue(combined['representatives_preserved'])
        with self.assertRaisesRegex(RuntimeError, 'representative'):
            self.record(selected=torch.tensor([2, 3]), previous_selected=torch.tensor([2, 0]),
                        preserve_native_anchors=False, representative_indices=torch.tensor([0]))

    def test_representative_override_allows_stronger_incoming_to_replace_native_duplicate(self):
        memory, coarse = torch.randn(1, 4, 3), torch.randn(1, 4, 4)
        boxes = torch.stack((self.gt[0], self.gt[1], self.gt[0], self.gt[2]))[None]
        logits = torch.tensor([[[3.], [2.9], [4.], [2.8]]])
        pool = dict(memory=memory, coarse_unact=coarse, boxes=boxes, logits=logits,
                    selected_local=torch.tensor([[2, 0]]))
        output = dict(pool=pool, content=memory[:, [2, 0]], boxes_unact=coarse[:, [2, 0]],
                      enc_logits=logits, enc_boxes=boxes)
        override = RetainedSoftOverride(num_queries=2, mode='representative_soft')
        with torch.no_grad():
            result = override(None, (), output)
        torch.testing.assert_close(result['pool']['selected_local'], torch.tensor([[2, 1]]))
        torch.testing.assert_close(result['pool']['representative_mask'], torch.tensor([[True, False]]))
        self.assertTrue(result['pool']['penalty_explanation_verified'])
        self.assertGreater(float(result['pool']['selection_penalty'][0, 0]), 0.)
        self.assertIs(result['enc_logits'], logits)
        self.assertIs(result['enc_boxes'], boxes)
        self.assertIs(result['pool']['logits'], logits)
        torch.testing.assert_close(result['content'], memory[:, [2, 1]])
        torch.testing.assert_close(result['boxes_unact'], coarse[:, [2, 1]])
        torch.testing.assert_close(output['pool']['selected_local'], torch.tensor([[2, 0]]))


if __name__ == '__main__':
    unittest.main()
