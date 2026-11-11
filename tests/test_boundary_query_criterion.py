"""CPU checks for independent pool supervision around the D-FINE criterion."""

import importlib
import math
from pathlib import Path
import unittest

import torch
from torch import nn


MODULE_PATH = Path(__file__).resolve().parents[1] / "src/zoo/dfine/boundary_query_criterion.py"


class RecordingCriterion(nn.Module):
    def __init__(self):
        super().__init__()
        self.last_call = None

    def forward(self, outputs, targets, **kwargs):
        self.last_call = (outputs, targets, kwargs)
        return {"loss_detection": outputs["pred_boxes"].square().mean()}


def make_pool(boxes, neighbors=None):
    batch, count, _ = boxes.shape
    if neighbors is None:
        neighbors = torch.arange(count).roll(-1)[None, :, None].expand(batch, -1, -1)
    return {
        "boxes": boxes,
        "logits": torch.zeros(batch, count, 2, requires_grad=True),
        "exists_logits": torch.zeros(batch, count, requires_grad=True),
        "representative_logits": torch.zeros(batch, count, requires_grad=True),
        "relation_logits": torch.zeros(neighbors.shape, requires_grad=True),
        "neighbor_indices": neighbors,
        "neighbor_valid": torch.ones(neighbors.shape, dtype=torch.bool),
        "ids": (torch.arange(count) + 5000)[None].expand(batch, -1),
        "selected_local": torch.arange(min(300, count))[None].expand(batch, -1),
    }


class BoundaryQueryCriterionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.assertTrue(MODULE_PATH.exists(), "BoundaryQueryCriterion implementation is not present yet")
        self.module = importlib.import_module("src.zoo.dfine.boundary_query_criterion")

    def test_wrapper_preserves_detection_inputs_and_strips_only_query_aux(self):
        base = RecordingCriterion()
        criterion = self.module.BoundaryQueryCriterion(base)
        boxes = torch.tensor([[[.5, .5, .1, .1]]])
        pool = make_pool(boxes)
        enc_aux = [{"pred_boxes": torch.ones(1, 300, 4)}]
        outputs = {"pred_boxes": torch.ones(1, 300, 4, requires_grad=True),
                   "enc_aux_outputs": enc_aux, "query_aux_outputs": pool}
        targets = [{"boxes": boxes[0], "labels": torch.tensor([0])}]
        losses = criterion(outputs, targets, epoch=7)
        called_outputs, called_targets, kwargs = base.last_call
        self.assertNotIn("query_aux_outputs", called_outputs)
        self.assertIs(called_outputs["enc_aux_outputs"], enc_aux)
        self.assertIs(called_targets, targets)
        self.assertEqual(kwargs, {"epoch": 7})
        self.assertIs(outputs["query_aux_outputs"], pool)
        self.assertEqual(set(losses), {"loss_detection", "loss_query_exists", "loss_query_rep", "loss_query_relation"})
        self.assertEqual(criterion.__inject__, ["base_criterion"])
        from src.core.workspace import GLOBAL_CONFIG
        self.assertIn("BoundaryQueryCriterion", GLOBAL_CONFIG)

    def test_no_aux_preserves_base_loss_only(self):
        base = RecordingCriterion()
        outputs = {"pred_boxes": torch.ones(1, 300, 4, requires_grad=True)}
        losses = self.module.BoundaryQueryCriterion(base)(outputs, [])
        self.assertEqual(set(losses), {"loss_detection"})
        self.assertEqual(losses["loss_detection"].item(), 1)

    def test_hybrid_labels_keep_center_scale_gate_and_ambiguous_existence(self):
        boxes = torch.tensor([[.5, .5, .2, .2], [.649, .5, .2, .2],
                              [.59, .59, .1, .1], [.5, .5, .02, .02]])
        gt = torch.tensor([[.5, .5, .2, .2]])
        labels = self.module._make_labels(boxes, gt)
        torch.testing.assert_close(labels["exists"], torch.tensor([1., 0., 1., 0.]))
        gt = torch.tensor([[.5, .5, .2, .2], [.52, .5, .2, .2]])
        ambiguous_boxes = torch.tensor([[.51, .5, .2, .2]] * 3 + [[.5, .5, .2, .2]])
        labels = self.module._make_labels(ambiguous_boxes, gt)
        torch.testing.assert_close(labels["owner"], torch.tensor([-2, -2, -2, 0]))
        self.assertTrue(labels["exists"].bool().all())
        self.assertEqual(labels["representative"].sum().item(), 2)
        ambiguous_negative = (labels["owner"] == -2) & (labels["representative"] == 0)
        self.assertTrue((labels["rep_weight"][ambiguous_negative] == 0).all())
        self.assertTrue((labels["anchor_weight"][:3] == 0).all())

    def test_labels_balance_gt_groups_and_do_not_force_uncovered_gt(self):
        gt = torch.tensor([[.3, .3, .1, .1], [.7, .7, .1, .1], [.9, .1, .01, .01]],
                          requires_grad=True)
        boxes = torch.tensor([[.3, .3, .1, .1]] * 3 + [[.7, .7, .1, .1]]
                             + [[.1, .7, .01, .01]] * 2, requires_grad=True)
        labels = self.module._make_labels(boxes, gt)
        torch.testing.assert_close(labels["exists_weight"], torch.tensor([1 / 3] * 3 + [1., 1., 1.]))
        self.assertEqual(labels["representative"].sum().item(), 2)
        self.assertEqual(labels["representative"][:3].sum().item(), 1)
        self.assertEqual(labels["representative"][3].item(), 1)
        negative_first_gt = labels["representative"][:3] == 0
        torch.testing.assert_close(labels["rep_weight"][:3][negative_first_gt], torch.full((2,), .5))
        torch.testing.assert_close(labels["rep_weight"][4:], torch.full((2,), .5))
        self.assertTrue(all(not value.requires_grad for value in labels.values()))

    def test_ambiguous_candidates_have_existence_but_no_relation_gradient(self):
        boxes = torch.tensor([[[.51, .5, .2, .2]] * 3 + [[.5, .5, .2, .2]]],
                             requires_grad=True)
        gt = torch.tensor([[.5, .5, .2, .2], [.52, .5, .2, .2]])
        pool = make_pool(boxes, torch.tensor([[[3], [3], [3], [0]]]))
        labels = self.module._make_labels(boxes[0], gt)
        ambiguous_negative = (labels["owner"] == -2) & (labels["representative"] == 0)
        self.assertTrue(ambiguous_negative.any())
        losses = self.module.BoundaryQueryCriterion(RecordingCriterion())(
            {"pred_boxes": torch.ones(1, 300, 4), "query_aux_outputs": pool},
            [{"boxes": gt, "labels": torch.tensor([0, 1])}],
        )
        self.assertTrue(all(torch.isfinite(value) for value in losses.values()))
        sum(losses.values()).backward()
        self.assertTrue((pool["exists_logits"].grad[0, :3] < 0).all())
        self.assertTrue((pool["representative_logits"].grad[0, ambiguous_negative] == 0).all())
        self.assertTrue((pool["relation_logits"].grad == 0).all())
        self.assertIsNone(boxes.grad)

    def test_balanced_bce_is_unchanged_by_many_equal_backgrounds_or_gt_duplicates(self):
        base = self.module._balanced_bce(torch.tensor([2., -2., .5]),
                                         torch.tensor([1., 1., 0.]), torch.ones(3))
        expanded = self.module._balanced_bce(
            torch.tensor([2.] * 500 + [-2.] + [.5] * 700),
            torch.tensor([1.] * 501 + [0.] * 700),
            torch.tensor([1 / 500] * 500 + [1.] * 701),
        )
        torch.testing.assert_close(base, expanded)

    def test_default_loss_weights_and_relation_balance(self):
        boxes = torch.tensor([[[.2, .2, .1, .1], [.8, .8, .1, .1]]])
        neighbors = torch.tensor([[[0, 1], [0, 1]]])
        pool = make_pool(boxes, neighbors)
        outputs = {"pred_boxes": torch.ones(1, 300, 4), "query_aux_outputs": pool}
        targets = [{"boxes": boxes[0], "labels": torch.tensor([0, 1])}]
        losses = self.module.BoundaryQueryCriterion(RecordingCriterion())(outputs, targets)
        self.assertAlmostEqual(losses["loss_query_exists"].item(), math.log(2) / 2, places=6)
        self.assertAlmostEqual(losses["loss_query_rep"].item(), math.log(2) / 2, places=6)
        self.assertAlmostEqual(losses["loss_query_relation"].item(), math.log(2) / 4, places=6)

    def test_batch_with_different_gt_counts_supervises_all_unselected_candidates(self):
        first = torch.tensor([[.25, .25, .1, .1]] * 600 + [[.8, .8, .1, .1]] * 600)
        second = torch.tensor([[.25, .25, .1, .1]] * 600 + [[.75, .75, .1, .1]] * 600)
        pool = make_pool(torch.stack([first, second]).requires_grad_())
        targets = [{"boxes": torch.tensor([[.25, .25, .1, .1]], requires_grad=True), "labels": torch.tensor([0])},
                   {"boxes": torch.tensor([[.25, .25, .1, .1], [.75, .75, .1, .1]], requires_grad=True),
                    "labels": torch.tensor([0, 1])}]
        prediction = torch.ones(2, 300, 4, requires_grad=True)
        losses = self.module.BoundaryQueryCriterion(RecordingCriterion())(
            {"pred_boxes": prediction, "query_aux_outputs": pool}, targets
        )
        sum(losses.values()).backward()
        for key in ("exists_logits", "representative_logits"):
            self.assertTrue(torch.isfinite(pool[key].grad).all())
            self.assertTrue((pool[key].grad[:, 300:].abs().sum(1) > 0).all())
        self.assertTrue(torch.isfinite(pool["relation_logits"].grad).all())
        self.assertGreater(pool["relation_logits"].grad.abs().sum().item(), 0)
        self.assertIsNone(pool["boxes"].grad)
        self.assertIsNone(pool["logits"].grad)
        self.assertTrue(all(target["boxes"].grad is None for target in targets))
        self.assertGreater(prediction.grad.abs().sum().item(), 0)

    def test_empty_gt_has_finite_negative_losses_and_zero_relation_gradient(self):
        pool = make_pool(torch.tensor([[[.5, .5, .1, .1]] * 4]))
        outputs = {"pred_boxes": torch.ones(1, 300, 4, requires_grad=True), "query_aux_outputs": pool}
        targets = [{"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}]
        losses = self.module.BoundaryQueryCriterion(RecordingCriterion())(outputs, targets)
        self.assertAlmostEqual(losses["loss_query_exists"].item(), math.log(2) / 2, places=6)
        self.assertAlmostEqual(losses["loss_query_rep"].item(), math.log(2) / 2, places=6)
        self.assertEqual(losses["loss_query_relation"].item(), 0)
        sum(losses.values()).backward()
        for key in ("exists_logits", "representative_logits", "relation_logits"):
            self.assertTrue(torch.isfinite(pool[key].grad).all())
        self.assertTrue((pool["relation_logits"].grad == 0).all())


if __name__ == "__main__":
    unittest.main()
