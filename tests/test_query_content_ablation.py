"""CPU checks for strict EMA evaluation and fixed-selection content ablation."""
import importlib
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn


def runner():
    return importlib.import_module('tools.evaluate_query_content_ablation')


def frontend_output():
    return dict(pool=dict(ids=torch.tensor([[10, 20, 30, 40]]),
                          selected_local=torch.tensor([[1, 3]])),
                boxes_unact=torch.arange(8.).reshape(1, 2, 4),
                enc_logits=torch.arange(12.).reshape(1, 4, 3))


class QueryContentAblationTests(unittest.TestCase):
    def save(self, payload):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'best.pth'
        torch.save(payload, path)
        return path

    def test_loads_entire_ema_instead_of_raw_model(self):
        model = nn.Linear(3, 2)
        state = {key: torch.full_like(value, 7.) for key, value in model.state_dict().items()}
        path = self.save(dict(ema=dict(module=state), model=model.state_dict(), epoch=3,
                              metrics=dict(coco_eval_bbox=[.25] * 12)))
        info = runner().load_trained_ema(model, path)
        self.assertEqual(info['epoch'], 3)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, state[key]))

    def test_rejects_missing_ema_and_partial_or_wrong_shape_state(self):
        model = nn.Linear(3, 2)
        with self.assertRaisesRegex(ValueError, 'ema'):
            runner().load_trained_ema(model, self.save(dict(model=model.state_dict())))
        for state in ({'weight': model.weight},
                      dict(weight=torch.zeros(1), bias=model.bias),
                      {**model.state_dict(), 'unexpected': torch.ones(1)}):
            with self.subTest(keys=list(state)), self.assertRaises(RuntimeError):
                runner().load_trained_ema(model, self.save(dict(ema=dict(module=state),
                    epoch=3, metrics=dict(coco_eval_bbox=[.25] * 12))))

    def test_selection_audit_accepts_identical_output(self):
        audit = runner().SelectionAudit()
        audit(None, (), frontend_output())
        audit.begin_disabled()
        audit(None, (), frontend_output())
        self.assertTrue(audit.result()['passed'])

    def test_selection_audit_records_changed_order_or_set_without_raising(self):
        for selected in ([[3, 1]], [[0, 3]]):
            with self.subTest(selected=selected):
                audit = runner().SelectionAudit()
                audit(None, (), frontend_output())
                audit.begin_disabled()
                changed = frontend_output()
                changed['pool']['selected_local'] = torch.tensor(selected)
                audit(None, (), changed)
                result = audit.result()
                self.assertFalse(result['passed'])
                self.assertEqual(result['mismatched_batches']['selected_indices'], 1)

    def test_selection_audit_rejects_box_score_or_batch_count_changes(self):
        for key in ('boxes_unact', 'enc_logits', 'batch_count'):
            with self.subTest(key=key):
                audit = runner().SelectionAudit()
                audit(None, (), frontend_output())
                audit.begin_disabled()
                if key != 'batch_count':
                    changed = frontend_output()
                    changed[key][0, 0, 0] += 1
                    audit(None, (), changed)
                self.assertFalse(audit.result()['passed'])


if __name__ == '__main__':
    unittest.main()
