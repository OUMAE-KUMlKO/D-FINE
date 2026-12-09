import importlib
import importlib.util
from types import SimpleNamespace
import unittest

import torch


class EvidenceDiagnosisTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.diagnose_single_content_evidence'),
                             'isolated evidence diagnosis is missing')
        self.module = importlib.import_module('tools.diagnose_single_content_evidence')

    def test_stratified_cycles_are_reproducible_and_never_cross_groups(self):
        logits = torch.tensor([[2., 0.]]*8 + [[0., 2.], [2., 0.], [0., 0.]])
        boxes = torch.tensor([[.5, .5, .04, .04]]*9 + [[.5, .5, .2, .2], [.5, .5, .04, .04]])
        first, keys = self.module.grouped_permutation(logits, boxes, (640, 640), 17, 0)
        repeated, _ = self.module.grouped_permutation(logits, boxes, (640, 640), 17, 0)
        other, _ = self.module.grouped_permutation(logits, boxes, (640, 640), 17, 1)
        self.assertTrue(torch.equal(first, repeated))
        self.assertFalse(torch.equal(first, other))
        self.assertTrue(torch.equal(keys, keys[first]))
        self.assertTrue(torch.all(first[:8] != torch.arange(8)))
        self.assertTrue(torch.equal(first[8:], torch.arange(8, 11)))
        self.assertEqual(sorted(first.tolist()), list(range(11)))

    def test_replacement_rebinds_only_bridge_evidence_and_preserves_frontend_storage(self):
        original = torch.arange(24.).reshape(1, 4, 2, 1, 3)
        output = dict(pool=dict(selected_boundary_evidence=original), marker=torch.tensor(7))
        bridge = SimpleNamespace(_evidence=original.flatten(2))
        before = original.clone()
        permutation = torch.tensor([[1, 0, 3, 2]])
        self.module.replace_bridge_evidence(bridge, output, permutation)
        self.assertTrue(torch.equal(original, before))
        self.assertEqual(output['marker'].item(), 7)
        self.assertNotEqual(bridge._evidence.data_ptr(), original.data_ptr())
        self.assertTrue(torch.equal(bridge._evidence, before.flatten(2)[:, [1, 0, 3, 2]]))

    def test_fixed_coarse_pairs_are_reused_when_final_boxes_change(self):
        coarse = torch.tensor([[.2, .2, .1, .1], [.7, .7, .1, .1]])
        target = dict(boxes=torch.tensor([[15., 15., 25., 25.], [65., 65., 75., 75.]]),
                      labels=torch.tensor([0, 1]), area=torch.tensor([100., 100.]))
        pairs = self.module.fixed_coarse_pairs(coarse, target, (100, 100))
        logits = torch.tensor([[2., -2.], [-2., 2.]])
        correct = self.module.fixed_pair_metrics(coarse, logits, pairs)
        swapped = self.module.fixed_pair_metrics(coarse.flip(0), logits, pairs)
        self.assertEqual(pairs['query_ids'].tolist(), [0, 1])
        self.assertTrue(all(abs(value-1.) < 1e-5 for value in correct['final_iou']))
        self.assertEqual(swapped['final_iou'], [0., 0.])
        self.assertEqual(correct['gt_score'], swapped['gt_score'])

    def test_padding_records_are_counted_once_in_image_order(self):
        records, observed = self.module.unique_records([
            [dict(image_id=2, value='first'), dict(image_id=1, value='one')],
            [dict(image_id=2, value='padding')]])
        self.assertEqual(observed, 3)
        self.assertEqual([row['image_id'] for row in records], [1, 2])
        self.assertEqual(records[1]['value'], 'first')


if __name__ == '__main__':
    unittest.main()
