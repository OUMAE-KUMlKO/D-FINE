#!/usr/bin/env python3
"""Freeze a 24-epoch original-C versus QKV-reconstruction fine-tuning pair."""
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
from tools.evaluate_query_content_ablation import metric_vector
from tools.prepare_query_attention import CHECKPOINT, checkpoint_info

INITIAL_PROBE = ROOT / 'output/g5_query_attention_init_20261124'
GROUPS = ('attention', 'C')
OVERLAY = ('tools/train_query_content.py', 'tools/prepare_query_attention_training.py',
           'tools/compare_query_attention_training.py', 'slurm_files/run_query_attention_training.slurm',
           'docs/query_improve_research/query_attention_24ep_plan_20261124.md')


def build_group_configs(base, output):
    configs = {}
    if (base['train_dataloader']['total_batch_size'] != 16
            or base['val_dataloader']['total_batch_size'] != 32):
        raise ValueError('Expected validated training/validation batch16/32')
    for group in GROUPS:
        config = deepcopy(base)
        config.update(epochs=24, seed=0, controlled_seed=0, resume=None, tuning=None,
                      output_dir=str(output / 'results' / group))
        config['DFINEBoundaryScore'].update(
            use_query_content=group == 'attention', content_attention=group == 'attention',
            content_query_conditioned=False, content_spatial_mode='none', content_spatial_residual=False,
            query_conditioned=False, detach_content_evidence=False)
        configs[group] = config
    return configs


def make_attention_checkpoint(original, state, measured_initial, expected_new_keys):
    import torch

    checkpoint_info(original)
    metric_vector(measured_initial)
    previous = original['ema']['module']
    new_keys = set(state) - set(previous)
    if (set(previous) - set(state) or not new_keys or new_keys != set(expected_new_keys)
            or any(not key.startswith('frontend.content_head.') for key in new_keys)):
        raise ValueError('Only the validated new attention head may be added to C')
    if any(not torch.equal(value, state[key]) for key, value in previous.items()):
        raise ValueError('Original C tensors differ between the two initialization states')
    return dict(epoch=36, source_epoch=36, ema=dict(module={
        key: value.detach().cpu().clone() for key, value in state.items()}),
        metrics=deepcopy(measured_initial), source_checkpoint=str(CHECKPOINT),
        checkpoint_role='untrained_attention_initialization', new_head_optimization_steps=0,
        initialized_new_keys=sorted(new_keys), initialization_seed=0,
        initialization='Archived C EMA plus fresh QKV head; metrics measured by job22770; no optimizer resume')


def prepare(output):
    import torch
    from tools.probe_query_attention import build_model

    read = lambda path: json.loads(path.read_text())
    probe_manifest = read(INITIAL_PROBE / 'manifest.json')
    evaluation = read(INITIAL_PROBE / 'evaluation.json')
    preflight = read(INITIAL_PROBE / 'preflight.json')
    if not (evaluation.get('passed') is True and evaluation.get('compatible') is True
            and evaluation.get('original_c_matches_checkpoint') is True
            and preflight.get('passed') is True):
        raise ValueError('The completed initialization/gradient probe must pass')
    source_parent = INITIAL_PROBE / 'source'
    # This experiment continues exactly the architecture that passed initialization.
    for relative in ('src/zoo/dfine/query_attention.py', 'src/zoo/dfine/boundary_score.py'):
        if (ROOT / relative).read_bytes() != (source_parent / relative).read_bytes():
            raise ValueError(f'Model changed since the measured initialization: {relative}')
    _, model, loaded = build_model(probe_manifest)
    original = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    expected = dict(C=original['metrics'], attention=evaluation['reconstructed_metrics'])
    if expected['C'] != evaluation['original_c_metrics']:
        raise ValueError('Archived C metrics differ from the initialization probe')
    checkpoint = make_attention_checkpoint(original, model.state_dict(), expected['attention'],
                                           loaded['initialized_new_keys'])
    original_count = sum(value.numel() for key, value in model.named_parameters()
                         if not key.startswith('frontend.content_head.'))
    added = sum(value.numel() for value in model.frontend.content_head.parameters())
    configs = build_group_configs(yaml.safe_load(Path(probe_manifest['config']).read_text()), output)
    for relative in OVERLAY:
        if not (ROOT / relative).is_file():
            raise FileNotFoundError(relative)
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    shutil.copytree(source_parent, source, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for relative in OVERLAY:
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    for group, config in configs.items():
        (source / f'configs/{group}.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    initial_path = output / 'initial_attention.pth'
    torch.save(checkpoint, initial_path)
    shutil.copy2(ROOT / 'slurm_files/run_query_attention_training.slurm', output / 'run_training.slurm')
    manifest = dict(source=str(source), source_parent=str(source_parent),
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        includes_uncommitted_attention_changes=True, original_c_checkpoint=str(CHECKPOINT),
        source_training_job_id=21385, source_epoch=36, checkpoint_component='ema.module',
        initialization_probe=str(INITIAL_PROBE), initialization_probe_job_id=22770,
        checkpoints=dict(attention=str(initial_path), C=str(CHECKPOINT)),
        expected_initial_metrics=expected, shared_initial_tensors_equal=True,
        initial_predictions_identical=False, new_head_optimization_steps=0,
        initialized_new_keys=loaded['initialized_new_keys'],
        parameters=dict(C=original_count, attention=original_count+added), added_parameters=added,
        groups_in_order=list(GROUPS), seed=0, epochs=24, primary_epoch=24,
        updates_per_epoch=404, expected_updates_per_group=9696,
        total_batch_size=16, validation_total_batch_size=32, content_attention=dict(attention=True, C=False),
        amp_init_scale=256, amp_growth_interval=9697, g5_update='trainable', bn_policy='eval_both',
        gradient_scope='native_all_parameters',
        optimizer=dict(name='AdamW', backbone_lr=1e-5, g5_lr=2.5e-5, frontend_lr=1e-3,
                       content_head_lr=1e-3, weight_decay=1.25e-4, norm_weight_decay=0., clip_max_norm=.1),
        ema=dict(scope='full_model', decay=.999, warmups=0),
        resume_optimizer=False, new_losses=[], decoder_queries=300, encoder_pool=1200, g5_layers=6, ddf=0,
        capacity=dict(steps=2, image_size=800, transient_state_discarded=True),
        zero_skips_required_for_comparison=True, complete_other_arm_if_training_has_skips=True,
        max_simultaneous_gpus=8, pinned_nodes=[],
        protocol='Two independent 24-epoch runs; main endpoint is own EMA at epoch24, best is secondary',
        overlay=list(OVERLAY), status='prepared')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(output=str(output), parameters=manifest['parameters'],
                         initial_AP={g: expected[g]['coco_eval_bbox'][0]*100 for g in GROUPS})), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'output/g5_query_attention_24ep_20261124')
    args = parser.parse_args()
    prepare(args.output_dir.resolve())
