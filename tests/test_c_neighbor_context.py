import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_c_native_score_anchor import TinyPoolDetector
from tools.c_neighbor_context import (NeighborContext, NeighborContextHead,
    install_neighbor_context_head, nearest_selected_neighbors, shuffle_neighbor_correspondence)


class NeighborContextTest(unittest.TestCase):
    def test_neighbors_use_class_geometry_self_exclusion_and_native_ties(self):
        boxes = torch.tensor([[[0., 0., .1, .1], [.1, 0., .1, .1], [.2, 0., .1, .1],
                               [.9, 0., .1, .1], [0., 0., .1, .1]]])
        classes = torch.tensor([[0, 0, 0, 1, 2]])
        neighbors, valid = nearest_selected_neighbors(boxes, classes, torch.tensor([[2, 0, 3]]))
        self.assertEqual(neighbors.tolist(), [[2, 2, 0, 0, 0]])
        self.assertEqual(valid.tolist(), [[True, True, True, False, False]])

    def test_shuffle_preserves_per_class_multiset_and_validity(self):
        classes = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1]])
        neighbors = torch.tensor([[1, 2, 3, 4, 5, 0, 7, 6]])
        valid = torch.ones_like(classes, dtype=torch.bool)
        shuffled = shuffle_neighbor_correspondence(neighbors, valid, classes)
        for label in (0, 1):
            mask = classes == label
            self.assertEqual(shuffled[mask].sort().values.tolist(), neighbors[mask].sort().values.tolist())
        self.assertFalse(bool((shuffled == torch.arange(8)[None]).any()))
        self.assertTrue(bool((shuffled != neighbors).any()))
        self.assertTrue(torch.equal(shuffled, shuffle_neighbor_correspondence(neighbors, valid, classes)))

    def test_real_parameter_count_and_shadow_gradient_isolation(self):
        torch.manual_seed(0)
        head = NeighborContextHead()
        self.assertEqual(sum(p.numel() for p in head.parameters()), 18497)
        base = torch.randn(1, 4, requires_grad=True)
        evidence = torch.randn(1, 4, 32, requires_grad=True)
        memory = torch.randn(1, 4, 256, requires_grad=True)
        neighbors = torch.tensor([[1, 0, 1, 1]])
        valid = torch.ones(1, 4, dtype=torch.bool)
        scores = head(base, evidence, memory, neighbors, valid)
        self.assertTrue(torch.equal(scores, base))
        scores.square().sum().backward()
        self.assertIsNone(base.grad)
        self.assertIsNone(evidence.grad)
        self.assertIsNone(memory.grad)
        self.assertGreater(float(head.projection[-1].weight.grad.norm()), 0)
        self.assertEqual(float(head.projection[0].weight.grad.norm()), 0)
        with torch.no_grad():
            head.projection[-1].weight.add_(-.01*head.projection[-1].weight.grad)
        head.zero_grad()
        head(base, evidence, memory, neighbors, valid).square().sum().backward()
        self.assertGreater(float(head.projection[0].weight.grad[:, 288:].norm()), 0)

    def test_zero_head_and_off_exact_with_single_sampling_and_complete_regather(self):
        torch.manual_seed(3)
        model = TinyPoolDetector().requires_grad_(False)
        baseline = model()
        head = install_neighbor_context_head(model)
        with NeighborContext(model) as context:
            for mode in ('local', 'shuffled'):
                context.mode = mode
                current = model()
                for key in ('pred_logits', 'pred_boxes'):
                    self.assertTrue(torch.equal(current[key], baseline[key]))
            with torch.no_grad():
                head.projection[-1].weight.copy_(torch.linspace(-3., 3., 32)[None])
            context.mode = 'local'
            with patch('torch.nn.functional.grid_sample', wraps=F.grid_sample) as sample:
                model()
                self.assertEqual(sample.call_count, 1)
            self.assertEqual(context.statistics()['self_neighbors'], 0)
            self.assertTrue(torch.equal(head(*context.inputs()), context.actual_scores))
            selected = context.pool['selected_local']
            for key, field in (('content', 'memory'), ('boxes_unact', 'coarse_unact')):
                source = context.pool[field]
                expected = source.gather(1, selected[..., None].expand(-1, -1, source.shape[-1]))
                self.assertTrue(torch.equal(context.output[key], expected))
                self.assertFalse(context.output[key].requires_grad)
            evidence = context.raw_evidence
            expected = evidence.gather(1, selected[..., None].expand(-1, -1, evidence.shape[-1]))
            self.assertTrue(torch.equal(context.pool['selected_boundary_evidence'].flatten(2), expected))
            head.enabled = False
            restored = model()
            for key in ('pred_logits', 'pred_boxes'):
                self.assertTrue(torch.equal(restored[key], baseline[key]))
        self.assertEqual(len(model.frontend._forward_hooks), 0)


if __name__ == '__main__':
    unittest.main()
