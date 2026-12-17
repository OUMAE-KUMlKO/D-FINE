from types import SimpleNamespace
import unittest

import torch

from tools import evaluate_c_score_content_transfer as driver


class ContentTransferDriverTest(unittest.TestCase):
    def test_reference_requires_original_predictions_pool_and_correspondence(self):
        pool = {name: torch.tensor([1.]) for name in driver.POOL_FIELDS}
        pool['ids'] = torch.tensor([3])
        pool['selected_local'] = torch.tensor([0])
        final = dict(pred_logits=torch.tensor([[.2, .4]]), pred_boxes=torch.ones(1, 4),
                     selected_local=torch.tensor([0]), selected_ids=torch.tensor([3]))
        record = dict(pool=pool, matched_pool_local=torch.tensor([0]), matched_gt=torch.tensor([0]),
                      gt_labels=torch.tensor([1]), gt_boxes=torch.ones(1, 4),
                      modes=dict(off=final, on=final))
        old = dict(pool={name: pool[name].clone() for name in ('ids', 'boxes', 'base_logits', 'logits')},
                   matched_pool_local=record['matched_pool_local'].clone(),
                   matched_gt=record['matched_gt'].clone(), gt_labels=record['gt_labels'].clone(),
                   gt_boxes=record['gt_boxes'].clone(),
                   modes=dict(original={name: value.clone() for name, value in final.items()}))
        self.assertTrue(driver.verify_off_reference({7: record}, {7: old}))
        old['modes']['original']['pred_logits'][0, 0] += .01
        with self.assertRaisesRegex(RuntimeError, 'pred_logits'):
            driver.verify_off_reference({7: record}, {7: old})

    def test_frontend_check_allows_only_detached_content_replacement(self):
        memory = torch.arange(6.).reshape(1, 2, 3)
        original = dict(content=memory, boxes_unact=torch.zeros(1, 2, 4),
                        pool=dict(selected_boundary_evidence=torch.zeros(1, 2, 4, 3, 32)),
                        enc_boxes=torch.ones(1, 3, 4))
        context = SimpleNamespace(enabled=True, original_output=original,
                                  output=dict(original, content=memory+1),
                                  new_content=memory+1)
        # A distinct tensor with the same intended content is acceptable.
        driver.check_content_only(context, context.output)
        context.output['boxes_unact'] = original['boxes_unact'].clone()
        with self.assertRaisesRegex(RuntimeError, 'boxes_unact'):
            driver.check_content_only(context, context.output)
        context.output = dict(original, content=(memory+1).requires_grad_())
        with self.assertRaisesRegex(RuntimeError, 'detach'):
            driver.check_content_only(context, context.output)


if __name__ == '__main__':
    unittest.main()
