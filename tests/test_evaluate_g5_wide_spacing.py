import unittest
from unittest.mock import patch

from tools import evaluate_g5_wide_band as wide
from tools import evaluate_g5_wide_spacing as spacing


class WideSpacingRunnerTests(unittest.TestCase):
    def test_evaluation_uses_fixed_geometry_and_restores_runner_on_failure(self):
        original_context = wide.experiment_context

        def evaluate(entry, model, postprocessor, loaded, spec, step, chunk):
            self.assertIs(wide.experiment_context, spacing.experiment_context)
            self.assertEqual((step, chunk), (2, 128))
            raise RuntimeError("deliberate evaluation failure")

        with patch.object(wide, "run_evaluation", evaluate):
            with self.assertRaisesRegex(RuntimeError, "deliberate evaluation failure"):
                spacing.run_evaluation(None, None, None, {}, {})
        self.assertIs(wide.experiment_context, original_context)


if __name__ == "__main__":
    unittest.main()
