"""Full-pool encoder matching must stay separate from decoder-slot matching."""

import unittest

import torch

from src.zoo.dfine.dfine_criterion import DFINECriterion
from src.zoo.dfine.matcher import HungarianMatcher


def predictions(centers):
    boxes = torch.tensor([[x, y, .16, .16] for x, y in centers])[None].requires_grad_()
    return {"pred_logits": torch.zeros(1, len(centers), 3, requires_grad=True), "pred_boxes": boxes}


def criterion():
    return DFINECriterion(HungarianMatcher({"cost_class": 2, "cost_bbox": 5, "cost_giou": 2}),
                          {"loss_vfl": 1, "loss_bbox": 5, "loss_giou": 2},
                          ["vfl", "boxes"], num_classes=3)


class BoundaryScoreCriterionTest(unittest.TestCase):
    def test_full_pool_matches_map_to_decoder_and_keep_encoder_positive_gradients(self):
        loss_fn = criterion()
        decoder_centers = [(.51, .51), (.21, .21)]
        outputs = predictions(decoder_centers)
        outputs.update(aux_outputs=[predictions(decoder_centers)], pre_outputs=predictions(decoder_centers),
                       enc_aux_outputs=[predictions([(.95, .05), (.21, .21), (.05, .95), (.81, .81), (.51, .51)])],
                       enc_meta={"class_agnostic": False, "selected_indices": torch.tensor([[4, 1]])},
                       up=torch.tensor(.5), reg_scale=4.)
        targets = [{"labels": torch.tensor([0, 1, 2]),
                    "boxes": torch.tensor([[.2, .2, .16, .16], [.5, .5, .16, .16], [.8, .8, .16, .16]])}]
        encoder = outputs["enc_aux_outputs"][0]
        encoder_match = loss_fn.matcher(encoder, targets)["indices"]
        self.assertEqual(encoder_match[0][0].tolist(), [1, 3, 4])
        mapped = loss_fn._map_encoder_indices(encoder_match, outputs["enc_meta"]["selected_indices"],
                                             num_candidates=5, decoder_shape=(1, 2))
        self.assertEqual(mapped[0][0].tolist(), [1, 0])
        self.assertEqual(mapped[0][1].tolist(), [0, 1])
        decoder_match = [(torch.tensor([0, 1]), torch.tensor([1, 0]))]
        expected_decoder = loss_fn.loss_boxes(outputs, targets, decoder_match, num_boxes=2)
        expected_encoder = loss_fn.loss_boxes(encoder, targets, encoder_match, num_boxes=3)
        losses = loss_fn(outputs, targets)
        torch.testing.assert_close(losses["loss_bbox"], expected_decoder["loss_bbox"] * 5)
        torch.testing.assert_close(losses["loss_bbox_enc_0"], expected_encoder["loss_bbox"] * 5)
        (losses["loss_vfl_enc_0"] + losses["loss_bbox_enc_0"] + losses["loss_giou_enc_0"]).backward()
        self.assertTrue(bool(torch.isfinite(encoder["pred_boxes"].grad).all()))
        for index, label in zip(*encoder_match[0]):
            self.assertGreater(float(encoder["pred_boxes"].grad[0, index].abs().sum()), 0.)
            self.assertLess(float(encoder["pred_logits"].grad[0, index, label]), 0.)
        self.assertEqual(float(encoder["pred_boxes"].grad[0, [0, 2]].abs().sum()), 0.)
        self.assertGreater(float(encoder["pred_logits"].grad[0, [0, 2]].sum()), 0.)

    def test_missing_metadata_preserves_legacy_go_losses_exactly(self):
        loss_fn = criterion()
        outputs = predictions([(.21, .21), (.71, .71), (.4, .4)])
        outputs.update(aux_outputs=[predictions([(.4, .4), (.71, .71), (.21, .21)])],
                       pre_outputs=predictions([(.21, .21), (.71, .71), (.4, .4)]),
                       enc_aux_outputs=[predictions([(.22, .22), (.72, .72), (.4, .4)])],
                       enc_meta={"class_agnostic": False}, up=torch.tensor(.5), reg_scale=4.)
        targets = [{"labels": torch.tensor([0, 1]),
                    "boxes": torch.tensor([[.2, .2, .16, .16], [.7, .7, .16, .16]])}]
        heads = [outputs, outputs["aux_outputs"][0], outputs["pre_outputs"], outputs["enc_aux_outputs"][0]]
        matches = [loss_fn.matcher(head, targets)["indices"] for head in heads]
        go = loss_fn._get_go_indices(matches[0], matches[1:])
        self.assertEqual(len(go[0][0]), 3)
        expected = {}
        for head, own_match, suffix in zip(heads, matches, ("", "_aux_0", "_pre", "_enc_0")):
            expected["loss_vfl" + suffix] = loss_fn.loss_labels_vfl(head, targets, own_match, 2)["loss_vfl"]
            for name, value in loss_fn.loss_boxes(head, targets, go, 3).items():
                expected[name + suffix] = value * loss_fn.weight_dict[name]
        actual = loss_fn(outputs, targets)
        self.assertEqual(actual.keys(), expected.keys())
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0, msg=key)

    def test_mapping_supports_batches_and_rejects_invalid_metadata(self):
        matches = [(torch.tensor([1, 3, 4]), torch.tensor([0, 1, 2])),
                   (torch.tensor([0, 2, 4]), torch.tensor([0, 1, 2]))]
        selected = torch.tensor([[4, 1], [2, 0]])
        mapped = criterion()._map_encoder_indices(matches, selected, 5, (2, 2))
        self.assertEqual([(a.tolist(), b.tolist()) for a, b in mapped],
                         [([1, 0], [0, 2]), ([1, 0], [0, 1])])
        for invalid in (selected.float(), selected[:, :1], torch.tensor([[4, 4], [2, 0]]),
                        torch.tensor([[5, 1], [2, 0]]), torch.tensor([[-1, 1], [2, 0]])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                criterion()._map_encoder_indices(matches, invalid, 5, (2, 2))


if __name__ == "__main__":
    unittest.main()
