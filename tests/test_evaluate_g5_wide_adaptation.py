from pathlib import Path
import unittest

import torch

from tools import evaluate_g5_wide_adaptation as runner


def cache_report(images, forwards):
    common = dict(head_calls=forwards, query_projection_calls=forwards, score_head_calls=forwards)
    first = dict(common, grid_builds=forwards, grid_cache_hits=0, projection_calls=forwards,
                 projection_skips=0, encode_calls=forwards, evidence_cache_hits=0,
                 grid_sample_calls=10 * images, strip_encoder_calls=10 * images,
                 edge_fusion_calls=10 * images)
    cached = dict(common, grid_builds=0, grid_cache_hits=forwards, projection_calls=0,
                  projection_skips=forwards, encode_calls=0, evidence_cache_hits=forwards,
                  grid_sample_calls=0, strip_encoder_calls=0, edge_fusion_calls=0)
    return dict(mode='shared_evidence', forwards=forwards, layers=[first] + [cached] * 5)


class G5WideAdaptationEvaluationTests(unittest.TestCase):
    def test_raw_component_and_metadata_override_leave_ema_spec_intact(self):
        base = dict(component='ema.module', checkpoint='/archive/best_ema.pth',
                    expected_checkpoint_metadata={'epoch': 86}, expected_state_tensors=1284)
        evidence = dict(cache_mode='shared_evidence', evidence_mode='wide_band',
                        wide_band_step_px=2., wide_chunk_size=128)
        state = {f'tensor.{i}': torch.empty(()) for i in range(1284)}
        checkpoint = dict(**evidence, arm='wide', epoch=1, completed_epochs=2, data_epoch=88,
                          training_scope=dict(**evidence, decoder_parameters=8045086, g5_parameters=177670,
                              all_batchnorm_statistics_frozen=True, checkpoint_strips=False,
                              checkpoint_encoding=True),
                          evaluation_component='model', initialization_component='ema', new_ema=False,
                          source_checkpoint='/archive/best_ema.pth', model=state)
        local = runner.paired_model_spec(base, Path('/output/epoch_02.pth'), checkpoint)
        self.assertEqual(local['component'], 'model')
        self.assertEqual(local['checkpoint'], '/output/epoch_02.pth')
        self.assertEqual(local['expected_checkpoint_metadata']['arm'], 'wide')
        self.assertEqual(local['expected_checkpoint_metadata']['epoch'], 1)
        self.assertEqual(base['component'], 'ema.module')
        self.assertEqual(base['expected_checkpoint_metadata'], {'epoch': 86})
        checkpoint['training_scope']['wide_chunk_size'] = 32
        with self.assertRaisesRegex(ValueError, 'training scope'):
            runner.paired_model_spec(base, Path('/output/epoch_02.pth'), checkpoint)

    def test_original_cache_count_is_per_image_in_batch_four(self):
        report = cache_report(images=8, forwards=2)
        runner.validate_original_counts(report, forwards=2, images=8)
        report['layers'][0]['grid_sample_calls'] = 20
        with self.assertRaisesRegex(ValueError, 'grid_sample_calls'):
            runner.validate_original_counts(report, forwards=2, images=8)


if __name__ == '__main__':
    unittest.main()
