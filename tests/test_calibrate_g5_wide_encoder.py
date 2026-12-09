import json
from pathlib import Path
import tempfile
import unittest

import torch

from tests.test_g5_cache_diagnostic import setup_model
from tools import calibrate_g5_wide_encoder as calibrator
from tests.test_g5_wide_band import candidate_grid


class CalibrateG5WideEncoderTests(unittest.TestCase):
    def test_train_image_split_is_deterministic_disjoint_and_balanced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.json'
            records = [dict(id=index, file_name=f'{index:04d}.jpg') for index in range(161)]
            path.write_text('{"images":' + json.dumps(records) + ', "annotations": unreadable}')
            fit, holdout = calibrator.image_split(path)
            self.assertEqual((len(fit), len(holdout)), (128, 32))
            self.assertFalse({record['id'] for record in fit}.intersection(record['id'] for record in holdout))
            self.assertEqual((fit, holdout), calibrator.image_split(path))
            for rank in range(8):
                self.assertEqual((len(fit[rank::8]), len(holdout[rank::8])), (16, 4))

    def test_captured_teacher_e_allows_student_backward_and_only_three_modules_export(self):
        with setup_model() as (teacher, inputs):
            teacher.requires_grad_(False)
            student = calibrator.WideEncoder(teacher.refiner.heads[0], (64, 64))
            source_state = {name: value.clone() for name, value in teacher.state_dict().items()}
            sample = calibrator.capture_teacher_sample(teacher, *inputs)
            self.assertTrue(all(not tensor.is_inference() and not tensor.requires_grad for tensor in sample))
            self.assertEqual(sample.target.shape, (3, 4, 33, 64))
            prediction = student(sample.source, sample.grid, sample.point_valid, sample.batch_indices)
            loss = calibrator.relative_squared_error(prediction, sample.target)
            loss.backward()
            for parameter in student.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
            torch.optim.SGD(student.parameters(), lr=.01).step()
            exported, updated = calibrator.calibrated_state(teacher, student)
            self.assertEqual(set(exported), set(source_state))
            self.assertTrue(any(not torch.equal(exported[name], source_state[name]) for name in updated))
            for name, value in source_state.items():
                self.assertTrue(torch.equal(value, teacher.state_dict()[name]))
                if name not in updated:
                    self.assertTrue(torch.equal(value, exported[name]), name)

    def test_fallback_metrics_count_queries_and_separate_errors(self):
        grid = candidate_grid([.2, 1.0])
        mask = torch.ones(grid.shape[:-1], dtype=torch.bool)
        fallback = calibrator.fallback_mask(grid, mask, (640, 640))
        self.assertEqual(fallback.tolist(), [False, True])
        target = torch.ones(2, 4, 33, 1)
        errors = calibrator.holdout_error_sums(target + torch.tensor([.5, .2])[:, None, None, None],
                                               target, fallback)
        result = calibrator.summarize_errors(errors)
        self.assertEqual(result['fallback']['queries'], 1)
        self.assertEqual(result['wide']['queries'], 1)
        self.assertAlmostEqual(result['fallback']['relative_rmse'], .2, places=6)
        self.assertAlmostEqual(result['wide']['relative_rmse'], .5, places=6)


if __name__ == '__main__':
    unittest.main()
