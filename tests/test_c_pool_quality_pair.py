from pathlib import Path
import unittest

import torch

from src.core import YAMLConfig
from tools.c_quality_rank_head import CQualityRankHead
from tools.train_c_pool_quality_pair import ARMS, pool_supervision
from tools.train_c_independent_missed_ranking_pair import head_gradient_report


class PoolQualityPairTest(unittest.TestCase):
    def test_both_full_pool_objectives_reach_head_without_original_gradients(self):
        config = Path(__file__).resolve().parents[1]/'configs/query_research/g5_c_wide_evidence_full120.yml'
        criterion = YAMLConfig(str(config)).criterion
        for arm in ARMS:
            with self.subTest(arm=arm):
                torch.manual_seed(11)
                head = CQualityRankHead(32, mode='joint_mlp')
                optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.)
                original = torch.randn(1, 4, 10, requires_grad=True)
                evidence = torch.randn(1, 4, 32, requires_grad=True)
                memory = torch.randn(1, 4, 256, requires_grad=True)
                boxes = torch.tensor([[[.5, .5, .1, .1], [.3, .3, .1, .1],
                                       [.7, .7, .1, .1], [.2, .8, .1, .1]]])
                pool = dict(logits=original.detach(), boxes=boxes, selected_local=torch.tensor([[0]]))
                targets = [dict(labels=torch.tensor([2]), boxes=boxes[0, 2:3].clone())]
                indices = [(torch.tensor([2]), torch.tensor([0]))]
                for step in range(2):
                    optimizer.zero_grad(set_to_none=True)
                    scores = head(original.amax(-1), evidence, memory)
                    loss, proxy, quality, positive = pool_supervision(
                        arm, criterion, pool, targets, indices, scores, 1.)
                    self.assertEqual(tuple(quality.shape), (1, 4))
                    self.assertEqual(positive.nonzero().tolist(), [[0, 2]])
                    self.assertEqual(float(quality[0, 2]), 1.)
                    torch.testing.assert_close(proxy.amax(-1), scores, rtol=0., atol=1e-6)
                    # Inspection stops at scores and must not populate parameter gradients.
                    gradient = torch.autograd.grad(loss, scores, retain_graph=True)[0]
                    self.assertTrue(bool(torch.isfinite(gradient).all()))
                    self.assertGreater(float(gradient.norm()), 0.)
                    self.assertTrue(all(parameter.grad is None for parameter in head.parameters()))
                    if arm == 'class_vfl':
                        expected = criterion.loss_labels_vfl(dict(pred_logits=proxy, pred_boxes=boxes),
                            targets, indices, 1.)['loss_vfl']
                        self.assertTrue(torch.equal(loss, expected))
                    loss.backward()
                    _, report = head_gradient_report(head, step)
                    self.assertGreater(report['readout_gradient_norm'], 0.)
                    self.assertEqual(report['input_projection_gradient_norm'] == 0., step == 0)
                    self.assertTrue(all(value.grad is None for value in (original, evidence, memory)))
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
                    optimizer.step()


if __name__ == '__main__':
    unittest.main()
