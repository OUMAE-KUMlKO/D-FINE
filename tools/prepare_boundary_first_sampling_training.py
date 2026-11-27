#!/usr/bin/env python3
"""Freeze one 24-epoch sampling fine-tune from the verified zero-head C state."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.prepare_boundary_first_sampling import build_config as short_config, make_initial_checkpoint
from tools.prepare_query_attention import CHECKPOINT, CONFIG, checkpoint_info

PROBE = ROOT / 'output/g5_boundary_first_sampling_20261125_r1'
PLAN = 'docs/query_improve_research/boundary_first_sampling_24ep_plan_20261125.md'
SLURM = 'slurm_files/run_boundary_first_sampling_training.slurm'


def build_config(base, output):
    config = short_config(base, output)
    config['epochs'] = 24
    return config


def validated_initialization(original, initial):
    if (initial.get('checkpoint_role') != 'untrained_first_sampling_initialization'
            or initial.get('new_head_optimization_steps') != 0
            or initial.get('metrics') != original.get('metrics')):
        raise ValueError('Long training requires the verified untrained initialization, not probe results')
    return make_initial_checkpoint(original, initial['ema']['module'])


def prepare(output):
    import torch

    reference = json.loads((PROBE / 'manifest.json').read_text())
    if not all(reference.get(key) is True for key in ('preflight_passed', 'initial_12_metrics_exact',
                                                     'diagnostics_passed')):
        raise ValueError('The existing sampling preflight and exact C reproduction must have passed')
    for relative in ('src/zoo/dfine/boundary_sampling.py', 'src/zoo/dfine/boundary_score.py',
                     'src/zoo/dfine/dfine_decoder.py'):
        if (ROOT / relative).read_bytes() != (PROBE / 'source' / relative).read_bytes():
            raise ValueError(f'Model differs from the verified sampling screen: {relative}')
    original = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    initial = torch.load(PROBE / 'initial_sampling.pth', map_location='cpu', weights_only=False)
    initial = validated_initialization(original, initial)
    config = build_config(yaml.safe_load(CONFIG.read_text()), output)
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    source.mkdir()
    for name in ('src', 'tools'):
        shutil.copytree(ROOT / name, source / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (source / 'configs').mkdir()
    config_path = source / 'configs/sampling.yml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    checkpoint_path = output / 'initial_sampling.pth'
    torch.save(initial, checkpoint_path)
    shutil.copy2(ROOT / PLAN, output / Path(PLAN).name)
    shutil.copy2(ROOT / SLURM, output / 'run_training.slurm')
    manifest = dict(mode='first_layer_stride8_sampling_24_epoch_finetune', status='prepared',
        checkpoint=str(CHECKPOINT), checkpoint_component='ema.module', source_training_job_id=21385,
        source_config=str(CONFIG), **checkpoint_info(original),
        source=str(source), config=str(config_path), training_checkpoint=str(checkpoint_path),
        initialization_reference=str(PROBE / 'initial_sampling.pth'),
        preflight_reference=str(PROBE / 'preflight.json'), initial_metrics_reference=str(PROBE / 'results/sampling/initial_metrics.json'),
        new_head_optimization_steps=0, probe_weights_used=False, model_equal_to_verified_probe=True,
        includes_uncommitted_changes=True,
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        seed=0, initialization_seed=0, epochs=24, primary_epoch=24,
        attempts_per_epoch=404, expected_attempted_updates=9696,
        total_batch_size=16, validation_total_batch_size=32, validation_images=548,
        amp_init_scale=256, amp_growth_interval=9697, bn_policy='eval', g5_update='trainable',
        backbone_lr=1e-5, g5_lr=2.5e-5, frontend_lr=1e-3, sampling_head_lr=1e-3,
        fixed_lr=True, optimizer_resume=False, ema_decay=.999, ema_warmups=0,
        ema_fixed_state_preserved=True, primary_component='ema.module', final_diagnostics_component='ema',
        parameters=31575380, head_parameters=18432, first_sampling_max_pixels=2.,
        first_sampling_layers=[0], first_sampling_levels=[0], extra_evidence_samples=0,
        original_c_control=False, max_gpus=8, pinned_nodes=[],
        interpretation='Single-seed longer-budget experiment; unchanged sampling mechanism; final epoch primary, best epoch secondary')
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(output=str(output), epochs=24, expected_attempts=9696,
                          initialization=str(checkpoint_path))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'output/g5_boundary_first_sampling_24ep_20261125')
    prepare(parser.parse_args().output_dir.resolve())
