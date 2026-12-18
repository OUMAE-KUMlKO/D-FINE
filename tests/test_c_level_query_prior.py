import unittest
from unittest.mock import patch

import torch
from torch import nn

from tools.c_level_query_prior import level_c_with_prior, load_query_prior, query_features


class SingleBatch(nn.Module):
    def __init__(self):
        super().__init__()
        self.frontend = nn.Identity()
        self.scores = nn.Parameter(torch.tensor([[[2.0, 1.0], [0.0, 3.0]]]))

    def forward(self, pool):
        self.frontend(dict(pool=pool))
        return dict(pred_logits=self.scores, pred_boxes=pool['boxes'])


class PriorTest(unittest.TestCase):
    def setUp(self):
        self.pool = dict(
            selected_local=torch.tensor([[1, 0]]),
            ids=torch.tensor([[0, 8000]]),
            base_logits=torch.tensor([[[2.0, 1.0], [6.0, 3.0]]]),
            boxes=torch.tensor([[[0.5, 0.5, 1 / 640, 1 / 640], [0.4, 0.4, 1 / 640, 1 / 640]]]),
        )

    def test_feature_order(self):
        expected = torch.tensor([[[6.0, 3.0, 0.0, 0.0, 1.0, 1.0], [2.0, 1.0, 0.0, 0.0, 0.0, 0.0]]])
        self.assertTrue(torch.equal(query_features(self.pool), expected))

    @patch('tools.c_level_query_prior.level_c_selection')
    def test_additive_ranking_and_restore(self, selection):
        model = SingleBatch().eval()
        old = model(self.pool)
        with level_c_with_prior(model):
            new = model(self.pool)
        selection.assert_called_once()
        self.assertIs(old['pred_boxes'], new['pred_boxes'])
        delta = query_features(self.pool) @ load_query_prior('cpu')
        self.assertTrue(torch.equal(new['pred_logits'], old['pred_logits'] + delta[..., None]))
        self.assertTrue(torch.equal(new['pred_logits'].argmax(-1), old['pred_logits'].argmax(-1)))
        self.assertIs(old['pred_logits'], model(self.pool)['pred_logits'])
        self.assertFalse(model.frontend._forward_hooks or model._forward_hooks)
