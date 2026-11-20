#!/usr/bin/env python3
"""Prepare and compare two matched frozen-C probes differing only in DN supervision."""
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
GROUPS = ('all_losses_control', 'normal_only')


def compare_supervision(initials, statuses):
    reasons = []
    for name, supervision in zip(GROUPS, ('all', 'normal_only')):
        status = statuses[name]
        if not (status.get('status') == 'completed' and status.get('mode') == 'frozen'
                and status.get('optimizer_updates') == 300 and status.get('attempted_updates') == 300
                and status.get('skipped_updates') == 0 and status.get('total_batch_size') == 16
                and status.get('content_supervision') == supervision):
            reasons.append(f'{name}: protocol or completed update budget mismatch')
        if not 0 <= status.get('disabled_max_metric_deviation', float('inf')) <= 1e-5:
            reasons.append(f'{name}: disabling content did not recover C')
    vectors = [initials[name]['coco_eval_bbox'] for name in GROUPS]
    vectors += [statuses[name]['metrics']['coco_eval_bbox'] for name in GROUPS]
    if any(len(vector) != 12 or not all(math.isfinite(x) for x in vector) for vector in vectors):
        reasons.append('invalid COCO metrics')
    if any(abs(a-b) > 1e-8 for a, b in zip(vectors[0], vectors[1])):
        reasons.append('C initial metrics differ across groups')
    result = dict(comparable=not reasons, reasons=reasons, signal_for_followup=False)
    if reasons:
        return result

    def delta(after, before):
        return {metric: 100 * (after[i]-before[i]) for i, metric in enumerate(('AP', 'AP50', 'AP75', 'APs'))}

    def positive(changes):
        return changes['AP'] >= -1e-8 and (changes['AP75'] > 1e-8 or changes['APs'] > 1e-8)

    result.update(all_vs_c=delta(vectors[2], vectors[0]), normal_vs_c=delta(vectors[3], vectors[1]),
                  normal_vs_all=delta(vectors[3], vectors[2]), initial_metrics=initials,
                  final_metrics={name: statuses[name]['metrics'] for name in GROUPS})
    result['signal_for_followup'] = positive(result['normal_vs_c']) and positive(result['normal_vs_all'])
    result['interpretation'] = 'Single 300-update diagnostic; no automatic joint continuation or stable-gain claim'
    return result


def prepare(output):
    from tools.prepare_query_content_run import prepare as prepare_base
    prepare_base(output)
    source = output / 'source'
    extras = ('tools/prepare_query_content_supervision_run.py', 'tools/diagnose_query_content.py',
              'slurm_files/run_g5_query_content_supervision.slurm',
              'slurm_files/run_g5_query_content_diagnosis.slurm', 'tests/test_query_content_supervision.py',
              'docs/query_improve_research/content_supervision_plan_20261120.md')
    for relative in extras:
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    head_config = yaml.safe_load((source / 'configs/query_content.yml').read_text())
    configs = []
    for name in GROUPS:
        config = copy.deepcopy(head_config)
        config['output_dir'] = str(output / 'results' / name)
        (source / f'configs/{name}.yml').write_text(yaml.safe_dump(config, sort_keys=False))
        config.pop('output_dir')
        configs.append(config)
    if configs[0] != configs[1] or not configs[0]['DFINEBoundaryScore']['use_query_content']:
        raise ValueError('Both supervision probes must use the same enabled content head')
    shutil.copy2(ROOT / 'output/g5_c_query_content_diagnosis_20261120/diagnosis.json', output / 'prior_diagnosis.json')
    manifest = json.loads((output / 'manifest.json').read_text())
    for key in ('paired_epochs', 'paired_condition', 'capacity_steps', 'capacity_image_size'):
        manifest.pop(key, None)
    manifest.update(groups_in_order=list(GROUPS), modes={name: 'frozen' for name in GROUPS},
                    content_supervision=dict(zip(GROUPS, ('all', 'normal_only'))),
                    effective_updates_per_group=300, total_batch_size=16, model_unchanged=True,
                    overlay=manifest['overlay'] + list(extras), automatic_joint_training=False,
                    prior_capacity_passed='job22293: batch16, 800x800, 8GPU, 2 full updates, max5308.99MiB')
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
        result = compare_supervision({name: read(name, 'initial_metrics') for name in GROUPS},
                                     {name: read(name, 'status') for name in GROUPS})
        (args.experiment_root / 'supervision_comparison.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)
        sys.exit(0 if result['comparable'] else 4)


if __name__ == '__main__':
    main()
