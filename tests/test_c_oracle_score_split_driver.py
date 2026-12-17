from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tools import diagnose_c_oracle_score_split as driver


class ScoreSplitDriverTest(unittest.TestCase):
    def test_wrappers_restore_and_close_without_running_network_during_installation(self):
        class Model:
            def __call__(self, *_):
                raise AssertionError('Capture installation must not call the network')

        captures = []

        class Capture:
            def __init__(self, model):
                self.model, self.entered, self.closed = model, False, False
                captures.append(self)

            def __enter__(self):
                self.entered = True
                return self

            def close(self):
                self.closed = True

        for fail in (False, True):
            with self.subTest(fail=fail):
                model = Model()
                build = lambda args: (object(), model, dict(epoch=85, expected_metrics=[.3]))
                with patch.object(driver.provider, 'build_model', build), patch.object(driver, 'LQEScoreCapture', Capture):
                    saved = (driver.provider.build_model, driver.provider.write_json,
                             driver.base.final_record, driver.base.summarize)
                    with driver.instrument_driver(SimpleNamespace()):
                        cfg, actual, metadata = driver.provider.build_model(SimpleNamespace())
                        self.assertIs(actual, model)
                        self.assertEqual(metadata['method'], driver.METHOD)
                        self.assertTrue(captures[-1].entered)
                    self.assertEqual(saved, (driver.provider.build_model, driver.provider.write_json,
                                             driver.base.final_record, driver.base.summarize))
                    self.assertTrue(captures[-1].closed)
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, 'injected failure'):
                            with driver.instrument_driver(SimpleNamespace()):
                                driver.provider.build_model(SimpleNamespace())
                                raise RuntimeError('injected failure')
                        self.assertEqual(saved, (driver.provider.build_model, driver.provider.write_json,
                                                 driver.base.final_record, driver.base.summarize))
                        self.assertTrue(captures[-1].closed)

    def test_reference_comparison_checks_original_fields_and_allows_only_added_observations(self):
        old = {7: dict(selected_oracle=torch.tensor([2, 0]),
                       final=dict(oracle=dict(pred_logits=torch.tensor([[.5, -.5]]))))}
        current = {7: dict(selected_oracle=torch.tensor([2, 0]),
            final=dict(oracle=dict(pred_logits=torch.tensor([[.5, -.5]]), raw_logits=torch.tensor([[.2, -.8]]))))}
        self.assertEqual(driver.verify_reference_records(current, old)['images'], 1)
        current[7]['selected_oracle'][0] = 1
        with self.assertRaisesRegex(RuntimeError, 'selected_oracle'):
            driver.verify_reference_records(current, old)
        current[7]['selected_oracle'][0] = 2
        current[7]['final']['oracle']['pred_logits'][0, 0] = .6
        with self.assertRaisesRegex(RuntimeError, 'pred_logits'):
            driver.verify_reference_records(current, old)


if __name__ == '__main__':
    unittest.main()
