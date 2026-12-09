#!/usr/bin/env python3
"""Freeze the 40-epoch tangent-detail-only experiment on sampling84 EMA."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE_RUN = ROOT / 'output/g5_sampling_v256_continue40_20261127_r1'
CHECKPOINT = SOURCE_RUN / 'sampling/results/best.pth'
REFERENCE = ROOT / 'output/g5_sampling_v256_best_onoff_20261128/sampling/ablation.json'


def prepare(output):
    from tools.train_tangent_sampling import build_model, HEAD_WEIGHT

    reference = json.loads(REFERENCE.read_text())
    if (not reference['passed'] or reference['checkpoint_load']['epoch'] != 83
            or Path(reference['checkpoint']).resolve() != CHECKPOINT):
        raise ValueError('Expected verified source84 sampling EMA')
    for name in ('train_tangent_sampling.py', 'probe_tangent_sampling.py'):
        if not (ROOT / 'tools' / name).is_file():
            raise FileNotFoundError(name)
    config = yaml.safe_load((SOURCE_RUN / 'source/configs/sampling.yml').read_text())
    config.update(epochs=40, resume=None, tuning=None, last_epoch=-1, seed=0,
        output_dir=str(output / 'results'), summary_dir=str(output / 'results/summary'),
        find_unused_parameters=False, use_wandb=False)
    config['HGNetv2']['pretrained'] = False
    config['DFINEBoundaryScore'].update(first_sampling_tangent_detail=True,
        first_weighting=False, first_sampling_query_conditioned=False, second_sampling=False)
    config['optimizer'] = dict(type='AdamW', lr=1e-4, betas=[.9, .999], weight_decay=1.25e-4,
        params=[dict(params=r'^first_sampling_head\.tangent_projection\.')])
    config['scaler'].update(init_scale=256., growth_interval=10000)
    config['ema'].update(decay=.99, warmups=0)
    config.pop('lr_scheduler', None)
    config.pop('lr_warmup_scheduler', None)
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    source.mkdir()
    for name in ('src', 'tools'):
        shutil.copytree(ROOT / name, source / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (source / 'configs').mkdir()
    config_path = source / 'configs/tangent.yml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    shutil.copy2(ROOT / 'slurm_files/run_tangent_sampling.slurm', output / 'run_training.slurm')
    shutil.copy2(ROOT / 'docs/query_improve_research/tangent_sampling_plan_20261128.md', output / 'plan.md')
    _, model, provenance = build_model(config_path, CHECKPOINT)
    trainable = {name: parameter.numel() for name, parameter in model.named_parameters() if parameter.requires_grad}
    if trainable != {HEAD_WEIGHT: 55296}:
        raise ValueError(f'Unexpected trainable parameters: {trainable}')
    manifest = dict(status='prepared', source=str(source), config=str(config_path),
        source_checkpoint=str(CHECKPOINT), reference_ablation=str(REFERENCE), source_component='ema.module',
        source_epoch=83, source_completed_epochs=84, includes_uncommitted_changes=True,
        trainable_parameters=trainable, total_parameters=sum(p.numel() for p in model.parameters()),
        epochs=40, seed=0, total_batch_size=16, validation_batch_size=32,
        expected_attempts=16160, learning_rate_start=1e-4, learning_rate_end=1e-5,
        schedule='epoch cosine inclusive endpoints', weight_decay=1.25e-4,
        old_parameters_frozen=True, bn_buffers_frozen=True, original_losses=True,
        ema_averaged_keys=[HEAD_WEIGHT], ema_decay=.99, extra_frontend_samples=0,
        g5_original_sampling_preserved=True, maximum_offset_pixels=2.,
        off_keeps_original_first_sampling=True, optimizer_resume=False, initialization=provenance,
        max_concurrent_gpus=8, pinned_nodes=[])
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(output=str(output), trainable=trainable, parameters=manifest['total_parameters'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'output/g5_tangent_sampling_head40_20261128')
    prepare(parser.parse_args().output_dir.resolve())
