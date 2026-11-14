"""Local checks for the boundary-score preflight's observable invariants."""

import unittest

import torch

from tools.preflight_boundary_score import (
    audit_frontend, audit_training_output, compare_predictions, validate_losses,
    unselected_logit_gradient,
)


def frontend_result():
    memory = torch.arange(24.).reshape(1, 4, 6)
    boxes_unact = torch.arange(16.).reshape(1, 4, 4) / 20
    logits = torch.randn(1, 4, 3, requires_grad=True)
    selected = torch.tensor([[0, 2]])
    return {
        "content": memory[:, [0, 2]].detach(),
        "boxes_unact": boxes_unact[:, [0, 2]].detach(),
        "enc_logits": logits,
        "enc_boxes": boxes_unact.sigmoid(),
        "pool": {"ids": torch.tensor([[10, 11, 12, 13]]), "memory": memory,
                 "coarse_unact": boxes_unact, "boxes": boxes_unact.sigmoid(),
                 "base_logits": logits, "logits": logits, "selected_local": selected,
                 "boundary_delta": torch.zeros_like(memory)},
    }


class BoundaryScorePreflightTest(unittest.TestCase):
    def test_query_inputs_stay_original_and_pool_prefix_is_native(self):
        result = frontend_result()
        checked = audit_frontend(result, torch.tensor([[10, 11]]), num_queries=2, pool_size=4)
        self.assertEqual(checked["pool_size"], 4)
        self.assertEqual(checked["ordinary_queries"], 2)
        with self.assertRaisesRegex(AssertionError, "native"):
            audit_frontend(result, torch.tensor([[11, 10]]), num_queries=2, pool_size=4)
        result["content"] = result["content"] + 1
        with self.assertRaisesRegex(AssertionError, "content"):
            audit_frontend(result, num_queries=2, pool_size=4)

    def test_duplicate_indices_and_changed_reference_are_rejected(self):
        result = frontend_result()
        result["pool"]["selected_local"] = torch.tensor([[0, 0]])
        with self.assertRaisesRegex(AssertionError, "unique"):
            audit_frontend(result, num_queries=2, pool_size=4)
        result = frontend_result()
        result["boxes_unact"] = result["boxes_unact"] + .1
        with self.assertRaisesRegex(AssertionError, "reference"):
            audit_frontend(result, num_queries=2, pool_size=4)

    def test_dense_auxiliary_metadata_and_no_old_auxiliary_path(self):
        result = frontend_result()
        outputs = {"pred_logits": torch.zeros(1, 2, 3), "pred_boxes": torch.zeros(1, 2, 4),
                   "enc_aux_outputs": [{"pred_logits": result["enc_logits"],
                                        "pred_boxes": result["enc_boxes"]}],
                   "enc_meta": {"selected_indices": result["pool"]["selected_local"]},
                   "dn_meta": {"dn_num_split": [4, 2]}}
        self.assertEqual(audit_training_output(outputs, result, num_queries=2, pool_size=4)["dn_queries"], 4)
        outputs["enc_meta"]["selected_indices"] = torch.tensor([[2, 0]])
        with self.assertRaisesRegex(AssertionError, "metadata"):
            audit_training_output(outputs, result, num_queries=2, pool_size=4)
        outputs["enc_meta"]["selected_indices"] = result["pool"]["selected_local"]
        outputs["query_aux_outputs"] = {}
        with self.assertRaisesRegex(AssertionError, "query_aux"):
            audit_training_output(outputs, result, num_queries=2, pool_size=4)

    def test_unselected_classification_gradient_is_measured_without_amp_scaling(self):
        pool = frontend_result()["pool"]
        scale = 1024.
        (pool["logits"].square().sum() * scale).backward()
        metrics = unselected_logit_gradient(pool, scale)
        outside = pool["logits"].detach()[:, [1, 3]] * 2
        self.assertEqual(metrics["nonzero"], int(torch.count_nonzero(outside)))
        self.assertAlmostEqual(metrics["norm"], float(outside.norm()), places=5)
        pool["logits"].grad[:, [1, 3]] = 0
        with self.assertRaisesRegex(AssertionError, "Unselected"):
            unselected_logit_gradient(pool, scale)

    def test_losses_require_native_terms_finite_values_and_disabled_ddf(self):
        losses = {key: torch.tensor(1.) for key in ("loss_vfl", "loss_bbox", "loss_giou", "loss_fgl")}
        losses["loss_ddf"] = torch.tensor(0.)
        validate_losses(losses)
        losses["loss_ddf"] = torch.tensor(.01)
        with self.assertRaisesRegex(AssertionError, "DDF"):
            validate_losses(losses)
        losses["loss_ddf"] = torch.tensor(0.)
        losses["loss_bbox"] = torch.tensor(float("nan"))
        with self.assertRaisesRegex(AssertionError, "Nonfinite"):
            validate_losses(losses)

    def test_prediction_comparison_catches_initialization_mismatch(self):
        expected = {"pred_logits": torch.zeros(1, 2, 3), "pred_boxes": torch.ones(1, 2, 4)}
        self.assertEqual(compare_predictions(expected, expected, num_queries=2),
                         {"pred_logits": 0., "pred_boxes": 0.})
        wrong = {**expected, "pred_boxes": expected["pred_boxes"] + .1}
        with self.assertRaises(AssertionError):
            compare_predictions(wrong, expected, num_queries=2)


if __name__ == "__main__":
    unittest.main()
