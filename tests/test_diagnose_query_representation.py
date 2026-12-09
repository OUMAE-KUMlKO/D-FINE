import unittest

import torch


class QueryCaptureTest(unittest.TestCase):
    def test_padding_dedup_keeps_first_rank_occurrence_despite_query_reordering(self):
        from tools.diagnose_query_representation import unique_records
        first = dict(image_id=7, gt_ids=torch.tensor([10]), boxes=torch.tensor([1, 2]))
        padding = dict(image_id=7, gt_ids=torch.tensor([10]), boxes=torch.tensor([2, 1]))
        rows, count = unique_records([[first], [padding]])
        self.assertEqual(count, 2)
        self.assertIs(rows[0], first)

    def test_native_topk_can_keep_non_argmax_class(self):
        from tools.diagnose_query_representation import post_indices
        logits = torch.tensor([[[4., 3.], [2., -2.]]])
        scores, query, labels = post_indices(logits, 3)
        self.assertEqual(query.tolist(), [[0, 0, 1]])
        self.assertEqual(labels.tolist(), [[0, 1, 0]])
        torch.testing.assert_close(scores, torch.tensor([[4., 3., 2.]]).sigmoid())

    def test_annotation_ids_follow_non_crowd_clipped_valid_boxes(self):
        from tools.diagnose_query_representation import annotation_ids
        annotations = [dict(id=1, bbox=[1, 1, 3, 3], category_id=0),
                       dict(id=2, bbox=[2, 2, 2, 2], category_id=1, iscrowd=1),
                       dict(id=3, bbox=[20, 2, 2, 2], category_id=1),
                       dict(id=4, bbox=[-1, 2, 3, 4], category_id=1)]
        target = dict(orig_size=torch.tensor([10, 20]), labels=torch.tensor([0, 1]),
                      boxes=torch.tensor([[10., 5., 40., 20.], [0., 10., 20., 30.]]))
        self.assertEqual(annotation_ids(annotations, target, (100, 100)).tolist(), [1, 4])


if __name__ == '__main__':
    unittest.main()
