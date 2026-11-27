#!/usr/bin/env python3
"""Freeze two native full runs with only a pretrained backbone in common."""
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
BASE = ROOT / 'configs/dfine/boundary_query_scratch80/common.yml'
C_CONFIG = Path('/cluster/home/zzy/D-FINE/desired_results/visdroen_g5_queryselection/source/configs/c_boundary_score.yml')
BACKBONE = ROOT / 'weight/hgnetv2/PPHGNetV2_B4_stage1.pth'
PLAN = ROOT / 'docs/query_improve_research/sampling_v256_full80_plan_20261125.md'
SLURM = ROOT / 'slurm_files/run_query_full80.slurm'
VARIANTS = ('sampling', 'v256')


def build_configs(base, boundary_options, output):
    if (base['DFINETransformer']['num_queries'] != 300
            or base['DFINETransformer']['num_layers'] != 6
            or base['DFINETransformer']['num_points'] != [3, 6, 3]
            or base['DFINECriterion']['weight_dict']['loss_ddf'] != 0
            or boundary_options['query_pool_size'] != 1200
            or not boundary_options['use_boundary_score']):
        raise ValueError('Expected original G5 structure, DDF off and C pool1200 selection')
    result = {}
    for variant in VARIANTS:
        cfg = deepcopy(base)
        cfg.pop('__include__', None)
        cfg.update(model='DFINEBoundaryScore', epochs=80, seed=0, controlled_seed=0,
                   resume=None, tuning=None, last_epoch=-1, use_wandb=False,
                   use_amp=True, find_unused_parameters=True, print_freq=50,
                   output_dir=str(output / variant / 'results'))
        cfg['HGNetv2'].update(pretrained=True, local_model_dir=str(BACKBONE.parent) + '/')
        cfg['scaler']['init_scale'] = 256
        cfg['train_dataloader']['total_batch_size'] = 16
        cfg['val_dataloader']['total_batch_size'] = 32
        cfg['DFINECriterion']['log_ddf_diagnostics'] = True
        options = deepcopy(boundary_options)
        options.update(first_sampling=variant == 'sampling', first_sampling_max_pixels=2.,
                       use_query_content=variant == 'v256', content_attention=variant == 'v256',
                       content_attention_value_source='feature' if variant == 'v256' else 'evidence',
                       content_attention_fixed_mass=None,
                       detach_content_evidence=False, content_query_conditioned=False,
                       content_spatial_mode='none', content_spatial_residual=False,
                       query_conditioned=False, selection_penalty=0.)
        cfg['DFINEBoundaryScore'] = options
        result[variant] = cfg
    return result


def check_shared_initialization(sampling, v256):
    import torch

    a = {k: v for k, v in sampling.items() if not k.startswith('first_sampling_head.')}
    b = {k: v for k, v in v256.items() if not k.startswith('frontend.content_head.')}
    if set(a) != set(b) or any(not torch.equal(a[k], b[k]) for k in a):
        raise ValueError('The two random detectors must have identical shared G5/C/backbone tensors')
    return len(a)


def prepare(output):
    import torch
    from src.core import YAMLConfig

    if not BACKBONE.is_file():
        raise FileNotFoundError(BACKBONE)
    required = [PLAN, SLURM, ROOT/'tools/train_query_full80.py', ROOT/'tools/probe_query_full80.py']
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    configs = build_configs(YAMLConfig(str(BASE)).yaml_cfg,
                            yaml.safe_load(C_CONFIG.read_text())['DFINEBoundaryScore'], output)
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    source.mkdir()
    for name in ('src', 'tools'):
        shutil.copytree(ROOT / name, source / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (source/'configs').mkdir()
    shutil.copy2(PLAN, output/PLAN.name)
    shutil.copy2(SLURM, output/'run_full80.slurm')
    pretrained = torch.load(BACKBONE, map_location='cpu', weights_only=False)
    states, group_info = {}, {}
    for variant, config in configs.items():
        config_path = source/'configs'/f'{variant}.yml'
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = YAMLConfig(str(config_path)).model
        backbone_state = model.backbone.state_dict()
        if any(key not in pretrained or not torch.equal(value, pretrained[key])
               for key, value in backbone_state.items()):
            raise ValueError('Backbone was not loaded exactly from the configured pretrained file')
        states[variant] = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if variant == 'sampling':
            if model.frontend.content_head is not None or model.first_sampling_head.projection.weight.count_nonzero():
                raise ValueError('Sampling initialization must have a zero spatial head and no content head')
        else:
            head = model.frontend.content_head
            if (model.first_sampling_head is not None or head.value_projection.in_features != 256
                    or head.fixed_boundary_mass is not None or not head.semantic_bias.requires_grad):
                raise ValueError('Expected original V256 with learned attention mass')
        group_info[variant] = dict(config=str(config_path), parameters=sum(p.numel() for p in model.parameters()),
                                   initial_parameters_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
        del model
    shared_count = check_shared_initialization(states['sampling'], states['v256'])
    for variant in VARIANTS:
        group = output/variant
        group.mkdir()
        path = group/'initialization.pth'
        state = dict(checkpoint_role='backbone_only_random_detector_initialization',
                     variant=variant, seed=0, optimization_steps=0, model=states[variant],
                     backbone_pretrained=str(BACKBONE), trained_detector_checkpoint=None,
                     shared_initial_tensors=shared_count)
        torch.save(state, path)
        group_info[variant].update(initialization=str(path), output_dir=str(group/'results'))
    manifest = dict(status='prepared', variants=group_info, epochs_per_variant=80, seed=0,
        initialization='Pretrained HGNetv2 B4 only; G5, C and variant heads randomly initialized',
        backbone_pretrained=str(BACKBONE), backbone_tensors_exact=True,
        shared_initial_tensors=shared_count, shared_tensors_exact=True, trained_detector_checkpoint=None,
        base_config=str(BASE), model_options_source=str(C_CONFIG), source=str(source),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        includes_uncommitted_changes=True, total_batch_size=16, validation_total_batch_size=32,
        attempts_per_epoch=404, expected_attempts_per_variant=32320, max_concurrent_gpus=8,
        scheduling='Slurm array of two tasks, concurrency 1', pinned_nodes=[],
        amp_init_scale=256, backbone_lr=1.25e-5, other_lr=2.5e-4,
        warmup_steps=500, lr_milestones=[500], stage2_start_epoch=72,
        ema_decay=.9999, ema_warmups=1000,
        native_stage_reloads_preserved=True, criterion_inputs_fp32=True,
        evaluated_checkpoints='Per-epoch evaluated weights saved before any native stage2 reload',
        primary_epoch=80, primary_component='ema.module', original_c_control=False)
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(output), shared_initial_tensors=shared_count,
                          parameters={k:v['parameters'] for k,v in group_info.items()})),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'output/g5_sampling_v256_full80_20261125')
    prepare(parser.parse_args().output_dir.resolve())
