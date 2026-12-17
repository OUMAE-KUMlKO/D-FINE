from pathlib import Path
import unittest

import torch

from src.core import YAMLConfig
from tools.c_independent_missed_ranking import independent_proxy_logits
from tools.c_quality_rank_head import CQualityRankHead
from tools.train_c_independent_missed_ranking_pair import head_gradient_report


class IndependentHeadGradientTest(unittest.TestCase):
    def test_original_pool_vfl_reaches_readout_then_projection_without_original_gradients(self):
        torch.manual_seed(11)
        config = Path(__file__).resolve().parents[1]/'configs/query_research/g5_c_wide_evidence_full120.yml'
        criterion = YAMLConfig(str(config)).criterion
        head = CQualityRankHead(32, mode='joint_mlp')
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.)
        original = torch.randn(1, 4, 10, requires_grad=True)
        evidence = torch.randn(1, 4, 32, requires_grad=True)
        memory = torch.randn(1, 4, 256, requires_grad=True)
        boxes = torch.tensor([[[.5, .5, .1, .1], [.3, .3, .1, .1], [.7, .7, .1, .1], [.2, .8, .1, .1]]])
        targets = [dict(labels=torch.tensor([0]), boxes=boxes[0, :1].clone())]
        indices = [(torch.tensor([0]), torch.tensor([0]))]
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            scores = head(original.amax(-1), evidence, memory)
            proxy = independent_proxy_logits(original, scores)
            torch.testing.assert_close(proxy.amax(-1), scores, rtol=0., atol=1e-6)
            loss = criterion.loss_labels_vfl(dict(pred_logits=proxy, pred_boxes=boxes), targets, indices, 1.)['loss_vfl']
            loss.backward()
            _, report = head_gradient_report(head, step)
            self.assertGreater(report['readout_gradient_norm'], 0.)
            if step == 0:
                self.assertEqual(report['input_projection_gradient_norm'], 0.)
            else:
                self.assertGreater(report['input_projection_gradient_norm'], 0.)
                self.assertFalse(torch.equal(proxy.detach(), original.detach()))
            self.assertTrue(all(value.grad is None for value in (original, evidence, memory)))
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
            optimizer.step()


if __name__ == '__main__':
    unittest.main()
