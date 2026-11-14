#!/usr/bin/env python3
"""Freeze archived G5 plus the boundary-score/full-pool training overlay."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ARCHIVE = Path('/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_ddf_off_seed0_ap28.5186')
GROUPS = ('c_boundary_score', 'b_pool_control')
OVERLAY = (
    'src/zoo/dfine/dfine_decoder.py', 'src/zoo/dfine/dfine_criterion.py',
    'src/zoo/dfine/boundary_score.py', 'tools/train_boundary_query.py',
    'tools/train_boundary_score.py', 'tools/preflight_boundary_score.py',
    'tools/prepare_boundary_score_run.py', 'slurm_files/run_g5_boundary_score80.slurm',
    'tests/test_boundary_score_model.py', 'tests/test_boundary_score_criterion.py',
    'tests/test_preflight_boundary_score.py', 'docs/research/g5_boundary_score80_20261111.md',
    'docs/research/g5_boundary_score80_strong_g5_20261112.md',
    'tests/test_boundary_score_redundancy.py', 'tests/test_train_boundary_score_control.py',
    'tests/test_boundary_score_representative.py',
    'tests/test_boundary_score_query_gate.py',
    'docs/research/g5_encoder_pool_supervision_20261113.md',
    'docs/research/g5_boundary_score_c2_20261113.md',
)


def configurations(output, selection_penalty=0.0, selection_iou_threshold=0.8,
                   selection_mode='retained', query_conditioned=False,
                   g5_only=False, epochs=80):
    from src.core import YAMLConfig

    configs = {}
    for group in (('g5_reference',) if g5_only else (*GROUPS, 'g5_reference')):
        config = YAMLConfig(str(ROOT / f'configs/dfine/boundary_score80/{group}.yml')).yaml_cfg
        config.pop('__include__', None)
        config['output_dir'] = str(output / 'results' / group)
        if g5_only:
            config['epochs'] = epochs
        if group in GROUPS and selection_penalty:
            config['DFINEBoundaryScore'].update(selection_penalty=selection_penalty,
                                              selection_iou_threshold=selection_iou_threshold,
                                              selection_mode=selection_mode)
        if group in GROUPS and query_conditioned:
            config['DFINEBoundaryScore']['query_conditioned'] = True
        if config['epochs'] != (epochs if g5_only else 80) or config['train_dataloader']['total_batch_size'] != 32:
            raise ValueError('Expected the requested epoch budget and total batch size 32')
        if config['HGNetv2']['pretrained'] or config.get('resume') or config.get('tuning'):
            raise ValueError('The runner must explicitly load only the archived G5 EMA')
        if config['DFINECriterion']['weight_dict']['loss_ddf'] != 0:
            raise ValueError('DDF must remain off')
        configs[group] = config
    if g5_only:
        return configs
    # The only architecture/configuration difference between B and C is this switch.
    left, right = (json.loads(json.dumps(configs[group])) for group in GROUPS)
    for config in (left, right):
        config.pop('output_dir')
        config['DFINEBoundaryScore'].pop('use_boundary_score')
    if left != right:
        raise ValueError('B/C configuration differs beyond the boundary-score switch')
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--checkpoint', type=Path, default=ARCHIVE / 'training/best_stg2.pth')
    parser.add_argument('--selection-penalty', type=float, default=0.0)
    parser.add_argument('--selection-iou-threshold', type=float, default=0.8)
    parser.add_argument('--selection-mode', choices=('retained', 'representative'), default='retained')
    parser.add_argument('--query-conditioned', action='store_true', help='Condition boundary channels on candidate memory')
    parser.add_argument('--c-only', action='store_true', help='Train C only; still preflight C and B')
    parser.add_argument('--g5-only', action='store_true', help='Train only the native G5 reference')
    parser.add_argument('--epochs', type=int, default=80)
    args = parser.parse_args()
    if args.epochs <= 0 or (not args.g5_only and args.epochs != 80):
        parser.error('--epochs must be positive; B/C training requires 80 epochs')
    if args.g5_only and (args.c_only or args.selection_penalty != 0 or args.query_conditioned):
        parser.error('--g5-only cannot be combined with --c-only, nonzero --selection-penalty, or --query-conditioned')
    output = args.output_dir.resolve()
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if args.selection_penalty < 0 or not 0 <= args.selection_iou_threshold < 1:
        raise ValueError('Selection penalty must be nonnegative and IoU threshold in [0,1)')
    configs = configurations(output, args.selection_penalty, args.selection_iou_threshold,
                             args.selection_mode, args.query_conditioned, args.g5_only, args.epochs)
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    source.mkdir()
    shutil.copytree(ARCHIVE / 'source/src', source / 'src',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for relative in OVERLAY:
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    registration = source / 'src/zoo/dfine/__init__.py'
    with registration.open('a') as handle:
        handle.write('\nfrom .boundary_score import DFINEBoundaryScore\n')
    (source / 'configs').mkdir()
    for group, config in configs.items():
        (source / f'configs/{group}.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    (output / 'logs').mkdir()
    manifest = dict(
        source_archive=str(ARCHIVE), checkpoint=str(checkpoint),
        checkpoint_weights='ema.module', initialization='same archived trained G5; fresh optimizer/EMA',
        source=str(source), source_base=str(ARCHIVE / 'source'), overlay=list(OVERLAY),
        groups_in_order=['g5_reference'] if args.g5_only else list(GROUPS[:1] if args.c_only else GROUPS),
        epochs_per_group=args.epochs, seed=0, total_batch_size=32,
        decoder_queries=300, encoder_aux_candidates=300 if args.g5_only else 1200,
        g5=dict(layers=6, bins=33, strip=[5,7], query_gate_channels=64, ddf=0),
        learning_rates=(dict(backbone=1e-5, g5=2.5e-5) if args.g5_only else
                        dict(backbone=1e-5, g5=2.5e-5, frontend=1e-3)), fixed_learning_rate=True,
        augmentation_stop_epoch=72, stage_checkpoint_reload=False,
        max_simultaneous_gpus=8, pinned_nodes=[],
        supervision=('native encoder Top300 / native matching / decoder detection losses' if args.g5_only else
                     'native encoder/decoder detection losses'),
        sampling_box_gradient=False, gt_used_for_query_selection=False,
        query_conditioned_boundary=args.query_conditioned,
        selection=dict(enabled=args.selection_penalty > 0, mode=args.selection_mode, penalty=args.selection_penalty,
                       iou_threshold=args.selection_iou_threshold,
                       anchors=('unpenalized selection intersect original Top300'
                                if args.selection_mode == 'retained' else
                                'selected local score peaks across original/incoming candidate sets'),
                       affected=('outside original Top300 only; requires higher-scoring anchor'
                                 if args.selection_mode == 'retained' else
                                 'lower-ranked candidates across original/incoming sets only'),
                       apply_to_encoder_loss=False),
        config_check=('native G5 reference with requested epoch budget' if args.g5_only else
                      'B/C differ only in use_boundary_score and output_dir'),
    )
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(output)


if __name__ == '__main__':
    main()
