import importlib
import importlib.util
from types import SimpleNamespace
import unittest

import torch


class PooledOnOffTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.evaluate_pooled_content_onoff'),
                             'The pooled-only ON/OFF evaluator is missing')
        self.entry = importlib.import_module('tools.evaluate_pooled_content_onoff')

    def test_uses_epoch88_ema_and_rejects_missing_pooled_or_wrong_epoch(self):
        weights = {f'original.{index}': torch.tensor(1.) for index in range(1272)}
        weights.update({f'boundary_content.head.{index}': torch.tensor(2.) for index in range(12)})
        weights.update({f'boundary_content.point_head.{index}': torch.tensor(3.) for index in range(8)})
        state = dict(epoch=87, completed_epochs=88, aggregation_order='pooled',
            ema={'module': weights}, model={'wrong_raw': torch.tensor(-1.)},
            metrics={'coco_eval_bbox': [.3]*12})
        actual, metrics = self.entry.checkpoint_ema(state)
        self.assertIs(actual, weights)
        self.assertEqual(metrics, [.3]*12)
        for invalid in (dict(state, epoch=86), dict(state, completed_epochs=120),
                        dict(state, aggregation_order='point'),
                        dict(state, ema={'module': {k: v for k, v in weights.items()
                                                  if not k.startswith('boundary_content.point_head.')}})):
            with self.assertRaises(ValueError): self.entry.checkpoint_ema(invalid)

    def test_only_pooled_switch_changes_and_failed_reproduction_stops_before_off(self):
        bridge = SimpleNamespace(enabled=True, point_enabled=True,
                                 point_head=SimpleNamespace(aggregation_order='pooled'))
        model = SimpleNamespace(boundary_content=bridge)
        calls = []
        def evaluate():
            calls.append((bridge.enabled, bridge.point_enabled))
            return [.31 if bridge.point_enabled else .30]*12
        result = self.entry.evaluate_onoff(model, evaluate, [.31]*12)
        self.assertEqual(calls, [(True, True), (True, False)])
        self.assertTrue(bridge.enabled and bridge.point_enabled)
        self.assertAlmostEqual(result['on_minus_off_metric_points'][0], 1.)
        calls.clear()
        with self.assertRaises(RuntimeError):
            self.entry.evaluate_onoff(model, evaluate, [.32]*12)
        self.assertEqual(calls, [(True, True)])
        self.assertTrue(bridge.enabled and bridge.point_enabled)


if __name__ == '__main__':
    unittest.main()
