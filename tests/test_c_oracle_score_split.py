import copy
import unittest

import torch
from torch import nn

from src.zoo.dfine.dfine_decoder import LQE


class TinyLQEModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.decoder = nn.Module()
        self.decoder.decoder.eval_idx = 2
        self.decoder.decoder.lqe_layers = nn.ModuleList([LQE(2, 8, 2, 4) for _ in range(6)])
        for index, layer in enumerate(self.decoder.decoder.lqe_layers):
            nn.init.constant_(layer.reg_conf.layers[-1].bias, index + 1.)

    def forward(self, raw, distribution, boxes):
        decoder = self.decoder.decoder
        self.last_logits = decoder.lqe_layers[decoder.eval_idx](raw, distribution)
        return dict(pred_logits=self.last_logits, pred_boxes=boxes)


def split_record():
    boxes = torch.tensor([.05, .95, .02, .02]).expand(300, 4).clone()
    boxes[100] = torch.tensor([.2, .2, .1, .1])
    boxes[99] = torch.tensor([.8, .8, .1, .1])
    raw = torch.full((300, 2), -20.)
    raw[:100, 0] = torch.linspace(5., 4., 100)
    raw[100, 0] = 6.
    raw[101:, 1] = torch.linspace(3., 2.5, 199)
    raw[0, 1] = 3.5
    quality = torch.zeros(300, 1)
    quality[100] = -4.
    final = raw + quality
    prediction = dict(pred_boxes=boxes, pred_logits=final, raw_logits=raw, quality_scalar=quality,
                      top300_indices=final.sigmoid().flatten().topk(300).indices,
                      raw_top300_indices=raw.sigmoid().flatten().topk(300).indices)
    return dict(gt_xyxy=torch.tensor([[.15, .15, .25, .25], [.75, .75, .85, .85]], dtype=torch.float64),
                gt_labels=torch.tensor([0, 0]), gt_small=torch.tensor([True, True]),
                swaps=dict(slots=torch.tensor([100]), gt_indices=torch.tensor([0])),
                final=dict(original=prediction, oracle=copy.deepcopy(prediction)))


class OracleScoreSplitTest(unittest.TestCase):
    def test_real_lqe_is_observed_once_at_effective_layer_without_changing_predictions(self):
        from tools.c_oracle_score_split import LQEScoreCapture, final_record
        torch.manual_seed(2)
        model = TinyLQEModel().eval()
        raw, distribution, boxes = torch.randn(1, 3, 2), torch.randn(1, 3, 20), torch.rand(1, 3, 4)
        original = model(raw, distribution, boxes)
        calls = [0] * 6
        handles = []
        for index, layer in enumerate(model.decoder.decoder.lqe_layers):
            def count(_module, _args, _output, layer_index=index):
                calls[layer_index] += 1
            handles.append(layer.reg_conf.register_forward_hook(count))
        state_keys = tuple(model.state_dict())
        with LQEScoreCapture(model) as capture:
            observed = model(raw, distribution, boxes)
            self.assertEqual(capture.layer_index, 2)
            self.assertEqual(calls, [0, 0, 1, 0, 0, 0])
            self.assertIs(observed['pred_logits'], model.last_logits)
            self.assertIs(observed['pred_boxes'], boxes)
            self.assertTrue(torch.equal(observed['pred_logits'], original['pred_logits']))
            split = observed['lqe_score_split']
            self.assertTrue(torch.equal(split['raw_logits'], raw))
            self.assertTrue(torch.equal(split['quality_scalar'], torch.full((1, 3, 1), 3.)))
            self.assertTrue(torch.equal(split['raw_logits']+split['quality_scalar'], observed['pred_logits']))
            self.assertTrue(torch.equal(raw.argmax(-1), observed['pred_logits'].argmax(-1)))
            self.assertFalse(any(value.requires_grad for value in split.values()))
            record = final_record(observed, 0)
            self.assertEqual(record['quality_scalar'].shape, (3, 1))
            self.assertEqual(record['raw_top300_indices'].numel(), 6)
        for handle in handles:
            handle.remove()
        self.assertNotIn('lqe_score_split', model(raw, distribution, boxes))
        self.assertEqual(state_keys, tuple(model.state_dict()))

    def test_raw_entrant_improvement_is_accompanied_by_other_gt_coverage_loss(self):
        from tools.c_oracle_score_split import summarize_score_split
        summary = summarize_score_split({1: split_record()})
        entrant = summary['entrants']['small']['first_limit']['global_top300']
        self.assertEqual(entrant['count'], 1)
        self.assertEqual(entrant['raw_gt_logit']['mean'], 6.)
        self.assertEqual(entrant['quality_scalar']['mean'], -4.)
        self.assertEqual(entrant['final_gt_logit']['mean'], 2.)
        self.assertEqual(entrant['raw_in_capped_top300'], 1)
        for mode in ('original', 'oracle'):
            capped = summary['fixed_box_coverage'][mode]['small']['top300_per_class100']['0.5']
            self.assertEqual(capped['normal_final_covered'], 1)
            self.assertEqual(capped['raw_covered'], 1)
            self.assertEqual(capped['gain'], 1)
            self.assertEqual(capped['loss'], 1)
            geometry = summary['fixed_box_coverage'][mode]['small']['geometry']['0.5']
            self.assertEqual(geometry['gain'], 0)
            self.assertEqual(geometry['loss'], 0)


if __name__ == '__main__':
    unittest.main()
