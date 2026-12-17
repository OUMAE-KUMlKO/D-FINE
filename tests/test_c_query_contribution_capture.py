import unittest

import torch

from src.zoo.dfine.postprocessor import DFINEPostProcessor
from tools.diagnose_c_query_contribution import prediction_query_indices


class PredictionIdentityTest(unittest.TestCase):
    def test_multiclass_topk_maps_back_to_query(self):
        output = {'pred_logits': torch.tensor([[[3., 4., -2.], [5., 1., 0.]]]),
                  'pred_boxes': torch.tensor([[[.2, .3, .1, .1], [.7, .6, .2, .2]]])}
        predictions = DFINEPostProcessor(num_classes=3, num_top_queries=4)(
            output, torch.tensor([[640, 480]]))
        indices = prediction_query_indices(output, predictions)
        self.assertEqual(indices[0].tolist(), [1, 0, 0, 1])
        self.assertTrue(torch.equal(predictions[0]['boxes'][1], predictions[0]['boxes'][2]))

    def test_rejects_postprocessor_label_mismatch(self):
        output = {'pred_logits': torch.tensor([[[3., 4., -2.], [5., 1., 0.]]]),
                  'pred_boxes': torch.full((1, 2, 4), .25)}
        predictions = DFINEPostProcessor(num_classes=3, num_top_queries=4)(
            output, torch.tensor([[640, 480]]))
        predictions[0]['labels'][0] = 2
        with self.assertRaises(ValueError):
            prediction_query_indices(output, predictions)


if __name__ == '__main__':
    unittest.main()
