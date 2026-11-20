#!/usr/bin/env python3
"""Prepare and compare matched frozen-C probes of query-conditioned content."""
import argparse
import copy
import json
import math
from pathlib import Path
import shutil
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GROUPS = ('unconditioned', 'conditioned')


def build_group_configs(base_config, output):
    configs = {}
    for name, conditioned in zip(GROUPS, (False, True)):
        config = copy.deepcopy(base_config)
        config['DFINEBoundaryScore'].update(use_query_content=True,
                                             content_query_conditioned=conditioned)
        if config['DFINEBoundaryScore'].get('query_conditioned') is not False:
            raise ValueError('C score query conditioning must remain disabled')
        if config['train_dataloader']['total_batch_size'] != 16:
            raise ValueError('Both probes require total batch size 16')
        config['output_dir'] = str(output / 'results' / name)
        configs[name] = config
    return configs


def compare_conditioning(initials, statuses):
    reasons = []
    for name in GROUPS:
        status = statuses[name]
        if not (status.get('status') == 'completed' and status.get('mode') == 'frozen'
                and status.get('optimizer_updates') == 300 and status.get('attempted_updates') == 300
                and status.get('skipped_updates') == 0 and status.get('total_batch_size') == 16
                and status.get('content_supervision') == 'all'):
            reasons.append(f'{name}: protocol or completed update budget mismatch')
        if not 0 <= status.get('disabled_max_metric_deviation', float('inf')) <= 1e-5:
            reasons.append(f'{name}: disabling content did not recover C')
    vectors = [initials[name]['coco_eval_bbox'] for name in GROUPS]
    vectors += [statuses[name]['metrics']['coco_eval_bbox'] for name in GROUPS]
    if any(len(vector) != 12 or not all(math.isfinite(x) for x in vector) for vector in vectors):
        reasons.append('invalid COCO metrics')
    if any(abs(a - b) > 1e-8 for a, b in zip(vectors[0], vectors[1])):
        reasons.append('C initial metrics differ across groups')
    result = dict(comparable=not reasons, reasons=reasons, signal_for_followup=False)
    if reasons:
        return result

    def delta(after, before):
        return {metric: 100 * (after[i] - before[i])
                for i, metric in enumerate(('AP', 'AP50', 'AP75', 'APs'))}

    def positive(changes):
        return changes['AP'] >= -1e-8 and (changes['AP75'] > 1e-8 or changes['APs'] > 1e-8)

    result.update(unconditioned_vs_c=delta(vectors[2], vectors[0]),
                  conditioned_vs_c=delta(vectors[3], vectors[1]),
                  conditioned_vs_unconditioned=delta(vectors[3], vectors[2]),
                  initial_metrics=initials,
                  final_metrics={name: statuses[name]['metrics'] for name in GROUPS})
    result['signal_for_followup'] = (positive(result['conditioned_vs_c'])
                                     and positive(result['conditioned_vs_unconditioned']))
    result['interpretation'] = ('Single-seed 300-update diagnostic; 8736 additional parameters; '
                                'no automatic long training or stable-gain claim')
    return result


def prepare(output):
    from tools.prepare_query_content_run import prepare as prepare_base
    prepare_base(output)
    source = output / 'source'
    control_path = source / 'configs/c_control.yml'
    control_config = yaml.safe_load(control_path.read_text())
    # The archived YAML loader retains unspecified keys from earlier configs.
    control_config['DFINEBoundaryScore']['content_query_conditioned'] = False
    control_path.write_text(yaml.safe_dump(control_config, sort_keys=False))
    extras = ('tools/prepare_query_conditioned_content_run.py',
              'slurm_files/run_g5_query_conditioned_content.slurm',
              'tests/test_query_conditioned_experiment.py',
              'tests/test_query_conditioned_content.py',
              'docs/query_improve_research/query_conditioned_content_plan_20261120.md')
    for relative in extras:
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    head_config = yaml.safe_load((source / 'configs/query_content.yml').read_text())
    for name, config in build_group_configs(head_config, output).items():
        (source / f'configs/{name}.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    manifest = json.loads((output / 'manifest.json').read_text())
    for key in ('paired_epochs', 'paired_condition', 'capacity_steps', 'capacity_image_size'):
        manifest.pop(key, None)
    manifest.update(groups_in_order=list(GROUPS), modes={name: 'frozen' for name in GROUPS},
                    content_supervision={name: 'all' for name in GROUPS},
                    content_query_conditioned=dict(zip(GROUPS, (False, True))),
                    effective_updates_per_group=300, total_batch_size=16,
                    content_head_parameters=dict(unconditioned=21536, conditioned=30272),
                    additional_conditioned_parameters=8736,
                    content_head='LN384, Linear384x32, GELU, zero Linear32x256; branch detach; '
                                 'conditioned adds detached query LN256, zero Linear256x32, 2*sigmoid gate',
                    overlay=manifest['overlay'] + list(extras), automatic_joint_training=False,
                    preflight=dict(config='configs/conditioned.yml',
                                   control_config='configs/c_control.yml',
                                   required_before_training=True),
                    prior_capacity_passed='job22293: batch16, 800x800, 8GPU, 2 full updates, max5308.99MiB',
                    capacity_retest=False)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    pack = commands.add_parser('prepare')
    pack.add_argument('--output-dir', required=True, type=Path)
    compare = commands.add_parser('compare')
    compare.add_argument('--experiment-root', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output_dir.resolve())
    else:
        def read(name, file):
            return json.loads((args.experiment_root / f'results/{name}/{file}.json').read_text())
        result = compare_conditioning({name: read(name, 'initial_metrics') for name in GROUPS},
                                      {name: read(name, 'status') for name in GROUPS})
        (args.experiment_root / 'conditioning_comparison.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)
        sys.exit(0 if result['comparable'] else 4)


if __name__ == '__main__':
    main()
