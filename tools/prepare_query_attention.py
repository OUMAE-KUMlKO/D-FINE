#!/usr/bin/env python3
"""Freeze the archived-C initialization and local-attention compatibility probe."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess

import yaml

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path('/cluster/home/zzy/D-FINE/desired_results/visdroen_g5_queryselection')
CHECKPOINT = ARCHIVE / 'results/c_boundary_score/best.pth'
CONFIG = ARCHIVE / 'source/configs/c_boundary_score.yml'


def checkpoint_info(checkpoint):
    state = checkpoint.get('ema', {}).get('module')
    metrics = checkpoint.get('metrics', {})
    vector = metrics.get('coco_eval_bbox', [])
    if (checkpoint.get('epoch') != 36 or not isinstance(state, dict)
            or not any(key.startswith('frontend.') for key in state)
            or any(key.startswith('frontend.content_head.') for key in state)
            or len(vector) != 12 or not all(math.isfinite(x) for x in vector)
            or abs(vector[0] - .29701146) > 1e-7):
        raise ValueError('Expected archived C job21385 epoch36 EMA and its twelve metrics')
    return dict(source_epoch=36, expected_metrics=metrics, original_state_tensors=len(state))


def prepare(output):
    import torch

    info = checkpoint_info(torch.load(CHECKPOINT, map_location='cpu', weights_only=False))
    config = yaml.safe_load(CONFIG.read_text())
    assert config['DFINETransformer']['num_queries'] == 300
    assert config['DFINETransformer']['num_layers'] == 6
    assert config['DFINECriterion']['weight_dict']['loss_ddf'] == 0
    assert config['DFINEBoundaryScore']['query_pool_size'] == 1200
    config['DFINEBoundaryScore'].update(
        use_query_content=True, content_attention=True, content_query_conditioned=False,
        content_spatial_mode='none', content_spatial_residual=False,
        query_conditioned=False, detach_content_evidence=False, selection_penalty=0.)
    config['HGNetv2']['pretrained'] = False
    config['train_dataloader']['total_batch_size'] = 16
    config['val_dataloader']['total_batch_size'] = 32
    config.update(output_dir=str(output), seed=0, controlled_seed=0, resume=None, tuning=None)
    required = ('src/zoo/dfine/query_attention.py', 'tools/probe_query_attention.py',
                'slurm_files/run_query_attention_probe.slurm')
    for path in required:
        if not (ROOT / path).is_file():
            raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    source.mkdir()
    for name in ('src', 'tools'):
        shutil.copytree(ROOT / name, source / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (source / 'configs').mkdir()
    config_path = source / 'configs/attention.yml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    shutil.copy2(ROOT / required[-1], output / 'run_probe.slurm')
    plan = ROOT / 'docs/query_improve_research/query_attention_reconstruction_plan_20261124.md'
    shutil.copy2(plan, output / plan.name)
    manifest = dict(checkpoint=str(CHECKPOINT), checkpoint_component='ema.module',
        source_training_job_id=21385, config=str(config_path), source=str(source),
        source_config=str(CONFIG), **info, initialization_seed=0,
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                              text=True).strip(),
        source_contains_uncommitted_attention_changes=True,
        initial_boundary_attention_mass=.01, validation_total_batch_size=32,
        validation_images=548, max_gpus=8, mode='initialization_and_two_step_gradient_only',
        thresholds=dict(max_ap_drop_pp=.10, max_relative_l2_p95=.05, min_cosine_p05=.995),
        interpretation='Original C content versus initial QKV reconstruction; no training gain claim',
        status='prepared')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(output=str(output), source_AP=info['expected_metrics']['coco_eval_bbox'][0]*100)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'output/g5_query_attention_init_20261124')
    args = parser.parse_args()
    prepare(args.output_dir.resolve())
