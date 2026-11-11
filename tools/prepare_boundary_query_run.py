#!/usr/bin/env python3
"""Freeze the archived G5 source plus the necessary boundary-query overlay."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ARCHIVE = Path('/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_ddf_off_seed0_ap28.5186')


def main():
    from src.core import YAMLConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--protocol', choices=('continuation24', 'scratch80', 'selection80', 'auxcontrol80', 'auxcontrol80_lowweight'), default='continuation24')
    args = parser.parse_args()
    scratch = args.protocol != 'continuation24'
    lowweight = args.protocol == 'auxcontrol80_lowweight'
    auxiliary_control = args.protocol in ('auxcontrol80', 'auxcontrol80_lowweight')
    selection_only = args.protocol == 'selection80' or auxiliary_control
    groups = (['aux_control'] if auxiliary_control else
              ['selection_only', 'g5_control'] if selection_only else ['boundary_query', 'g5_control'])
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    source.mkdir()
    shutil.copytree(ARCHIVE / 'source/src', source / 'src',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    overlay = [
        'src/zoo/dfine/dfine_decoder.py',
        'src/zoo/dfine/boundary_query_frontend.py',
        'src/zoo/dfine/boundary_query.py',
        'src/zoo/dfine/boundary_query_criterion.py',
        'tools/train_boundary_query.py',
        'tools/preflight_boundary_query.py',
        'tools/prepare_boundary_query_run.py',
        'slurm_files/run_g5_boundary_query_v1.slurm',
        'tests/test_boundary_query_model.py',
        'tests/test_boundary_query_criterion.py',
        'tests/test_boundary_query_training.py',
        'docs/research/g5_boundary_query_v1_20261107.md',
    ]
    if scratch:
        overlay.extend([
            'tools/train_boundary_query_scratch.py',
            'tools/preflight_boundary_query_scratch.py',
            'slurm_files/run_g5_boundary_query_scratch80.slurm',
            'tests/test_boundary_query_scratch_training.py',
            'tests/test_preflight_boundary_query_scratch.py',
            'docs/research/g5_boundary_query_scratch80_20261107.md',
        ])
    if selection_only:
        overlay.extend([
            'slurm_files/run_g5_boundary_selection80.slurm',
            'docs/research/g5_boundary_selection_only_20261108.md',
        ])
    if auxiliary_control:
        overlay.extend([
            'slurm_files/run_g5_boundary_aux_control80.slurm',
            'docs/research/g5_boundary_aux_control80_20261109.md',
        ])
    if lowweight:
        overlay.append('docs/research/g5_boundary_aux_control_lowweight80_20261110.md')
    for relative in overlay:
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    registration = source / 'src/zoo/dfine/__init__.py'
    with registration.open('a') as handle:
        handle.write('\nfrom .boundary_query import DFINEBoundaryQuery\n'
                     'from .boundary_query_criterion import BoundaryQueryCriterion\n')
    (source / 'configs').mkdir()
    config_directory = ('boundary_query_aux_control80' if auxiliary_control else
                        'boundary_query_selection80' if selection_only else
                        'boundary_query_scratch80' if scratch else 'boundary_query_v1')
    # The B-only run needs a G5 config for initialization checks, not another training group.
    config_groups = groups + ['g5_control'] if auxiliary_control else groups
    for group in config_groups:
        config_name = 'aux_control_lowweight' if lowweight and group == 'aux_control' else group
        config = YAMLConfig(str(ROOT / f'configs/dfine/{config_directory}/{config_name}.yml')).yaml_cfg
        config.pop('__include__', None)
        config['output_dir'] = str(output / 'results' / group)
        (source / f'configs/{group}.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    (output / 'logs').mkdir()
    (output / 'manifest.json').write_text(json.dumps(dict(
        archive=str(ARCHIVE), checkpoint=None if scratch else str(ARCHIVE / 'training/best_stg2.pth'),
        protocol=args.protocol,
        selection_only=selection_only,
        force_original_selection=auxiliary_control,
        backbone_checkpoint=str(ROOT / 'weight/hgnetv2/PPHGNetV2_B4_stage1.pth') if scratch else None,
        source=str(source), source_base=str(ARCHIVE / 'source'), overlay=overlay,
        groups_in_order=groups, epochs_per_group=80 if scratch else 24,
        max_simultaneous_gpus=8, pinned_nodes=[], seed=0, total_batch_size=32,
    ), indent=2) + '\n')
    print(output)


if __name__ == '__main__':
    main()
