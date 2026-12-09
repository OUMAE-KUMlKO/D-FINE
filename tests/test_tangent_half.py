"""Half scales only the tangent logits, while preserving the original sampler."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch

from tools.evaluate_tangent_half import (
    tangent_half, observe_half_coco, check_reference_record, canonical_reference_records,
)
from tools.diagnose_tangent_sampling import observe_model, paired_batch


class TangentHalfTests(unittest.TestCase):
    def test_reference_exact_check_follows_rank_order_padding_deduplication(self):
        from torch.utils.data import DistributedSampler

        references = {}
        for image_id in range(548):
            stage = dict(total_gt=1, gt_size_counts={'small':1,'medium':0,'large':0},
                query_indices=[2],gt_indices=[0],matched_gt_area=[240.],coarse_iou=[.6],
                off_iou=[.7],off_edge_abs_px=[[1.,2.,3.,4.]])
            references[image_id] = dict(image_id=image_id,predicted_small=[True,False],
                stages={name:deepcopy(stage) for name in ('pre_boxes','first_g5','final')})
        gathered = []
        for rank in range(8):
            indices = list(DistributedSampler(range(548),num_replicas=8,rank=rank,shuffle=False))
            records = [deepcopy(references[index]) for index in indices]
            if rank >= 4:
                self.assertEqual(indices[-1],rank-4)
                records[-1]['predicted_small'][0] = False
                with self.assertRaisesRegex(ValueError,'predicted-small'):
                    check_reference_record(records[-1],references[indices[-1]])
            gathered.append(dict(rank=rank,records=records))
        ordered,observed = canonical_reference_records(gathered,references)
        self.assertEqual(observed,552)
        self.assertEqual(len(ordered),548)
        self.assertEqual(ordered,[references[index] for index in range(548)])
        gathered[0]['records'][0]['stages']['final']['off_iou'][0] += .01
        with self.assertRaisesRegex(ValueError,'off_iou'):
            canonical_reference_records(gathered,references)

    def test_scale_precedes_tanh_preserves_original_projection_and_state(self):
        from src.zoo.dfine.boundary_sampling import BoundaryFirstSamplingHead
        head = BoundaryFirstSamplingHead(tangent_detail=True)
        torch.manual_seed(19)
        with torch.no_grad():
            head.projection.weight.normal_(std=.03)
            head.tangent_projection.weight.normal_(std=.02)
        model = SimpleNamespace(first_sampling_head=head)
        evidence = torch.randn(1, 3, 4, 3, 32)
        detail = torch.randn(1, 3, 4, 3, 3, 32)
        old = head.projection(head.norm(evidence.flatten(2)))
        new = head.tangent_projection(head.tangent_norm(detail.flatten(2)))
        before = {key:value.clone() for key,value in head.state_dict().items()}
        with tangent_half(model):
            actual = head(evidence, tangent_detail=detail).flatten(2)
        torch.testing.assert_close(actual, 2*(old+.5*new).tanh(), rtol=0, atol=0)
        self.assertFalse(torch.equal(actual, (old+new).tanh()))
        self.assertFalse(torch.equal(actual, 2*(.5*old+new).tanh()))
        for key,value in head.state_dict().items():
            self.assertTrue(torch.equal(value,before[key]))
        self.assertEqual(len(head.tangent_projection._forward_hooks),0)

    def test_real_half_capture_matches_reference_pairs_and_coco_only_sees_half(self):
        from tests.test_tangent_sampling import TangentSamplingTest
        from src.zoo.dfine.matcher import HungarianMatcher
        model = TangentSamplingTest().make_model().eval().requires_grad_(False)
        with torch.no_grad():
            model.first_sampling_head.tangent_projection.weight.normal_(std=.015)
        images = torch.randn(1, 16, 160, 192)
        targets = [dict(image_id=torch.tensor(7),labels=torch.tensor([0,1]),
            boxes=torch.tensor([[40.,50.,55.,66.],[90.,100.,145.,150.]]),
            area=torch.tensor([240.,2750.]),orig_size=torch.tensor([192,160]))]
        loader = SimpleNamespace(input_size_hw=(160,192),targets=targets)
        matcher = HungarianMatcher(weight_dict={'cost_class':2,'cost_bbox':5,'cost_giou':2})
        with observe_model(model,loader,matcher) as capture:
            full,_ = paired_batch(model,capture,images,targets)
        updates = []
        evaluator = SimpleNamespace(update=lambda results:updates.append(results))
        def postprocessor(output,sizes):
            self.assertEqual(sizes.tolist(),[[192,160]])
            return [dict(boxes=output['pred_boxes'][0].clone())]
        with tangent_half(model), observe_model(model,loader,matcher) as capture, \
                observe_half_coco(model,loader,postprocessor,evaluator) as observed:
            half,checks = paired_batch(model,capture,images,targets)
            self.assertTrue(all(checks.values()))
            self.assertEqual(capture.matcher_calls,1)
            self.assertEqual(observed['batches'],1)
        self.assertEqual(len(updates),1)
        self.assertEqual(set(updates[0]),{7})
        self.assertTrue(check_reference_record(half[0],full[0]))
        self.assertNotEqual(half[0]['sampling']['new_logit_mean_abs'],full[0]['sampling']['new_logit_mean_abs'])
        torch.testing.assert_close(torch.tensor(half[0]['sampling']['new_logit_mean_abs']),
            .5*torch.tensor(full[0]['sampling']['new_logit_mean_abs']),rtol=0,atol=0)
        altered = deepcopy(half[0]);altered['stages']['final']['off_iou'][0] += .01
        with self.assertRaisesRegex(ValueError,'off_iou'):
            check_reference_record(altered,full[0])
        altered = deepcopy(half[0]);altered['stages']['pre_boxes']['query_indices'][0] += 1
        with self.assertRaisesRegex(ValueError,'query_indices'):
            check_reference_record(altered,full[0])
        self.assertTrue(model.first_sampling_head.tangent_enabled)
        self.assertEqual(len(model.first_sampling_head.tangent_projection._forward_hooks),0)


if __name__ == '__main__':
    unittest.main()
