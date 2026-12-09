#!/usr/bin/env python3
"""Freeze the four-epoch query-conditioned first-sampling experiment."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE_RUN = ROOT/'output/g5_sampling_v256_continue40_20261127_r1'
CHECKPOINT = SOURCE_RUN/'sampling/results/best.pth'
REFERENCE = ROOT/'output/g5_sampling_v256_best_onoff_20261128/sampling/ablation.json'
PLAN = ROOT/'docs/query_improve_research/query_condition_sampling_plan_20261128.md'
SLURM = ROOT/'slurm_files/run_query_condition_sampling.slurm'
NEW_WEIGHT = 'first_sampling_head.query_projection.weight'


def prepare(output):
    from tools.train_query_condition_sampling import build_model

    report = json.loads(REFERENCE.read_text())
    if (not report['passed'] or not report['enabled_matches_checkpoint']
            or report['checkpoint_load']['epoch'] != 83
            or Path(report['checkpoint']).resolve() != CHECKPOINT):
        raise ValueError('Expected verified original sampling84 EMA reference')
    for name in ('train_query_condition_sampling.py', 'probe_query_condition_sampling.py',
                 'evaluate_query_condition_sampling.py'):
        if not (ROOT/'tools'/name).is_file():
            raise FileNotFoundError(name)
    config = yaml.safe_load((SOURCE_RUN/'source/configs/sampling.yml').read_text())
    config.update(epochs=4, resume=None, tuning=None, last_epoch=-1, seed=0,
                  output_dir=str(output/'results'), summary_dir=str(output/'results/summary'),
                  find_unused_parameters=False, use_wandb=False)
    config['HGNetv2']['pretrained'] = False
    config['DFINEBoundaryScore'].update(first_sampling_query_conditioned=True, second_sampling=False)
    config['optimizer'] = dict(type='AdamW', lr=1e-4, betas=[.9,.999], weight_decay=1.25e-4,
                              params=[dict(params=r'^first_sampling_head\.query_projection\.')])
    config['scaler'].update(init_scale=256., growth_interval=10000)
    config['ema'].update(decay=.99, warmups=0)
    config.pop('lr_scheduler', None)
    config.pop('lr_warmup_scheduler', None)
    output.mkdir(parents=True, exist_ok=False)
    source = output/'source'
    source.mkdir()
    for name in ('src', 'tools'):
        shutil.copytree(ROOT/name, source/name, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (source/'configs').mkdir()
    config_path = source/'configs/query_condition_sampling.yml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    shutil.copy2(PLAN, output/PLAN.name)
    shutil.copy2(SLURM, output/'run_training.slurm')
    cfg, model, provenance = build_model(config_path, CHECKPOINT)
    trainable = {name: value.numel() for name,value in model.named_parameters() if value.requires_grad}
    if trainable != {NEW_WEIGHT:8192}:
        raise ValueError(f'Unexpected trainable parameters: {trainable}')
    manifest = dict(status='prepared', source=str(source), config=str(config_path),
        source_checkpoint=str(CHECKPOINT), reference_ablation=str(REFERENCE),
        reference_metric_key='enabled_metrics', source_component='ema.module',
        source_epoch=83, source_completed_epochs=84,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        includes_uncommitted_changes=True, trainable_parameters=trainable,
        total_parameters=sum(value.numel() for value in model.parameters()),
        old_state_strict_load=True, new_projection_zero=True, initial_channel_weights=1.,
        condition_channels=32, condition_query_dim=256, extra_evidence_samples=0,
        query_source='original selected encoder content, detached',
        modified_layer=0, modified_feature_level=0, max_offset_pixels=2.,
        epochs=4, seed=0, total_batch_size=16, validation_batch_size=32,
        expected_attempts=1616, learning_rate=1e-4, weight_decay=1.25e-4,
        old_parameters_frozen=True, bn_buffers_frozen=True, original_losses=True,
        ema_averaged_keys=[NEW_WEIGHT], ema_decay=.99,
        primary_component='model', auxiliary_component='ema.module',
        final_modes=['normal','off','shuffle'], off_keeps_original_first_sampling=True,
        optimizer_resume=False, scaler_resume=False, initialization=provenance,
        max_concurrent_gpus=8, pinned_nodes=[])
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(output=str(output),trainable=trainable,
        parameters=manifest['total_parameters'],
        source_ap=provenance['expected_metrics']['coco_eval_bbox'][0])),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'output/g5_query_condition_sampling_head4_20261128')
    prepare(parser.parse_args().output_dir.resolve())
