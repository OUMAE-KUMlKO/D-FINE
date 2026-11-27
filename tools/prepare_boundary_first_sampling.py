#!/usr/bin/env python3
"""Freeze a 120-update first-layer sampling screen from the original C EMA."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.prepare_query_attention import CHECKPOINT, CONFIG, checkpoint_info

PLAN = 'docs/query_improve_research/boundary_guided_first_sampling_proposal_20261125.md'
SLURM = 'slurm_files/run_boundary_first_sampling.slurm'
NEW_WEIGHT = 'first_sampling_head.projection.weight'


def build_config(base, output):
    config = deepcopy(base)
    transformer, frontend = config['DFINETransformer'], config['DFINEBoundaryScore']
    if (transformer['num_queries'] != 300 or transformer['num_layers'] != 6
            or transformer['num_points'] != [3, 6, 3]
            or config['DFINECriterion']['weight_dict']['loss_ddf'] != 0
            or frontend['query_pool_size'] != 1200 or not frontend['use_boundary_score']
            or [frontend[k] for k in ('query_evidence_dim', 'query_along', 'query_normal')] != [32, 3, 3]):
        raise ValueError('Expected the original C/G5 structure and ordered boundary evidence')
    frontend.update(first_sampling=True, first_sampling_max_pixels=2.,
                    use_query_content=False, content_attention=False)
    config['HGNetv2']['pretrained'] = False
    config['train_dataloader']['total_batch_size'] = 16
    config['val_dataloader']['total_batch_size'] = 32
    # joint_probe exits after 120 attempts in epoch zero; this is not four-epoch training.
    config.update(epochs=4, seed=0, controlled_seed=0, resume=None, tuning=None,
                  output_dir=str(output / 'results/sampling'))
    return config


def make_initial_checkpoint(original, state):
    import torch

    checkpoint_info(original)
    old = original['ema']['module']
    if (set(state) != set(old) | {NEW_WEIGHT}
            or tuple(state[NEW_WEIGHT].shape) != (48, 384)
            or torch.count_nonzero(state[NEW_WEIGHT]).item()
            or any(not torch.equal(value, state[key]) for key, value in old.items())):
        raise ValueError('Only the zero 384-to-48 sampling projection may be added to exact C tensors')
    return dict(epoch=36, source_epoch=36,
                ema=dict(module={k: v.detach().cpu().clone() for k, v in state.items()}),
                metrics=deepcopy(original['metrics']), source_checkpoint=str(CHECKPOINT),
                metrics_status='C reference metrics; training must reproduce all twelve before updating',
                checkpoint_role='untrained_first_sampling_initialization',
                new_head_optimization_steps=0, initialized_new_keys=[NEW_WEIGHT])


def prepare(output):
    import torch
    from src.core import YAMLConfig

    original = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    info = checkpoint_info(original)
    config = build_config(yaml.safe_load(CONFIG.read_text()), output)
    required = (PLAN, SLURM, 'tools/probe_boundary_first_sampling.py',
                'tools/evaluate_boundary_first_sampling.py')
    for name in required:
        if not (ROOT / name).is_file():
            raise FileNotFoundError(name)
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    source.mkdir()
    for name in ('src', 'tools'):
        shutil.copytree(ROOT / name, source / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (source / 'configs').mkdir()
    config_path = source / 'configs/sampling.yml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = YAMLConfig(str(config_path)).model
    loaded = model.load_state_dict(original['ema']['module'], strict=False)
    if set(loaded.missing_keys) != {NEW_WEIGHT} or loaded.unexpected_keys:
        raise ValueError(f'Unexpected C state load: {loaded}')
    if model.frontend.content_head is not None:
        raise ValueError('Sampling screen must not contain a query content head')
    initial = make_initial_checkpoint(original, model.state_dict())
    training_checkpoint = output / 'initial_sampling.pth'
    torch.save(initial, training_checkpoint)
    shutil.copy2(ROOT / PLAN, output / Path(PLAN).name)
    shutil.copy2(ROOT / SLURM, output / 'run_probe.slurm')
    manifest = dict(mode='first_layer_stride8_sampling_120_attempt_screen', status='prepared',
        checkpoint=str(CHECKPOINT), checkpoint_component='ema.module', source_training_job_id=21385,
        source_config=str(CONFIG), **info, config=str(config_path), source=str(source),
        training_checkpoint=str(training_checkpoint), includes_uncommitted_changes=True,
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        parameters=sum(p.numel() for p in model.parameters()), head_parameters=18432,
        first_sampling_max_pixels=2., first_sampling_levels=[0], first_sampling_layers=[0],
        new_head_optimization_steps=0, initialization_seed=0, seed=0,
        attempted_updates=120, configured_epochs=4, completed_epochs=0,
        total_batch_size=16, validation_total_batch_size=32, validation_images=548,
        amp_init_scale=256, bn_policy='eval', optimizer_resume=False,
        backbone_lr=1e-5, g5_lr=2.5e-5, frontend_lr=1e-3, sampling_head_lr=1e-3,
        ema_decay=.999, ema_warmups=0, diagnostic_components=['model', 'ema'],
        primary_mechanism_component='model', max_gpus=8, pinned_nodes=[],
        original_c_control=False, extra_evidence_samples=0,
        interpretation='Short mechanism screen; raw and EMA ON/OFF are both prespecified, no long-run gain claim')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(output=str(output), parameters=manifest['parameters'],
                          new_head_parameters=18432, attempted_updates=120)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'output/g5_boundary_first_sampling_20261125')
    prepare(parser.parse_args().output_dir.resolve())
