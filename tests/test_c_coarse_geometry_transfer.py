import unittest
from types import SimpleNamespace

import torch


class CoarseGeometryTransferTest(unittest.TestCase):
    def test_distributed_padding_slots_exclude_only_the_four_repeated_images(self):
        from tools.diagnose_c_coarse_geometry_transfer import distributed_padding_mask
        records, padding = {}, []
        for rank in range(8):
            indices = list(torch.utils.data.DistributedSampler(range(548), num_replicas=8,
                           rank=rank, shuffle=False, drop_last=False))
            for start in range(0, len(indices), 4):
                batch = indices[start:start+4]
                mask = distributed_padding_mask(rank, start//4, 4, 8, 548, len(batch))
                for image_id, is_padding in zip(batch, mask):
                    if is_padding:
                        padding.append((rank, start//4, len(batch), image_id))
                    else:
                        self.assertNotIn(image_id, records)
                        records[image_id] = True
        self.assertEqual(set(records), set(range(548)))
        self.assertEqual(padding, [(4, 17, 1, 0), (5, 17, 1, 1), (6, 17, 1, 2), (7, 17, 1, 3)])

    def test_only_padding_skips_cache_comparison_but_preserves_internal_checks(self):
        from tools.diagnose_c_coarse_geometry_transfer import verify_cached_batch, padding_diagnostic
        old = dict(ids=torch.tensor([[4, 2]]), boxes=torch.zeros(1, 2, 4),
                   base_logits=torch.tensor([[[4., 5.], [2., 3.]]]), logits=torch.zeros(1, 2, 2),
                   selected_local=torch.tensor([[0]]))
        cached_pool = {key: value[0].flip(0) for key, value in old.items() if key != 'selected_local'}
        cached = dict(pool=cached_pool, gt_boxes=torch.zeros(1, 4), gt_labels=torch.tensor([0]),
                      modes=dict(original=dict(selected_local=torch.tensor([1]), selected_ids=torch.tensor([4]))))
        context = SimpleNamespace(original_pool=old, pool=dict(old))
        targets = [dict(image_id=0)]
        normalized = [dict(boxes=cached['gt_boxes'], labels=cached['gt_labels'])]
        with self.assertRaisesRegex(RuntimeError, 'key=ids'):
            verify_cached_batch(context, {}, targets, normalized, {0: cached}, off=False, padding=[False])
        verify_cached_batch(context, {}, targets, normalized, {0: cached}, off=False, padding=[True])
        diagnostic = padding_diagnostic(old, 0, cached, rank=4, batch_index=17, batch_size=1, image_id=0)
        self.assertFalse(diagnostic['pool_ids_order_exact'])
        self.assertTrue(diagnostic['pool_ids_set_exact'])
        self.assertTrue(diagnostic['selected_order_exact'])
        self.assertEqual(diagnostic['common_candidate_base_logits_max_abs_difference'], 0.)
        context.pool['logits'] = old['logits'] + 1
        with self.assertRaisesRegex(RuntimeError, 'original C field logits'):
            verify_cached_batch(context, {}, targets, normalized, {0: cached}, off=False, padding=[True])

    def test_coverage_counts_gt_independently_and_requires_the_gt_class(self):
        from tools.diagnose_c_coarse_geometry_transfer import coverage_masks
        boxes = torch.tensor([[.5, .5, .2, .2]])
        gt = torch.tensor([[.4, .4, .6, .6], [.4, .4, .6, .6]], dtype=torch.float64)
        result = coverage_masks(boxes, torch.tensor([[10., -10.]]), gt,
                                torch.tensor([0, 1]), topk=1)
        self.assertEqual(result['geometry']['0.75'].tolist(), [True, True])
        self.assertEqual(result['top300']['0.75'].tolist(), [True, False])

    def test_global_budget_and_then_per_class_budget_filter_different_detections(self):
        from tools.diagnose_c_coarse_geometry_transfer import coverage_masks
        boxes = torch.tensor([[.1, .1, .1, .1], [.2, .2, .1, .1], [.8, .8, .1, .1]])
        gt = torch.tensor([[.75, .75, .85, .85]], dtype=torch.float64)
        logits = torch.tensor([[8., -8.], [7., -8.], [6., -8.]])
        all_three = coverage_masks(boxes, logits, gt, torch.tensor([0]), topk=3, max_dets=2)
        self.assertTrue(all_three['top300']['0.5'].item())
        self.assertFalse(all_three['top300_per_class100']['0.5'].item())
        only_two = coverage_masks(boxes, logits, gt, torch.tensor([0]), topk=2, max_dets=100)
        self.assertTrue(only_two['geometry']['0.5'].item())
        self.assertFalse(only_two['top300']['0.5'].item())

    def test_coarse_groups_and_transfer_distinguish_existing_final_coverage(self):
        from tools.diagnose_c_coarse_geometry_transfer import coarse_groups, transition_counts
        old = torch.tensor([False, False, True, True, False])
        new = torch.tensor([True, True, False, True, False])
        groups = coarse_groups(old, new)
        self.assertEqual({key: int(value.sum()) for key, value in groups.items()},
                         dict(gain=2, loss=1, shared=1, neither=1))
        old_final = torch.tensor([True, False, True, True, False])
        new_final = torch.tensor([True, True, False, True, False])
        result = transition_counts(old_final, new_final, groups['gain'])
        self.assertEqual(result['old_covered'], 1)
        self.assertEqual(result['new_covered'], 2)
        self.assertEqual(result['gain'], 1)
        self.assertEqual(result['loss'], 0)
        self.assertEqual(result['old_final_already_covered_fraction'], .5)


if __name__ == '__main__':
    unittest.main()
