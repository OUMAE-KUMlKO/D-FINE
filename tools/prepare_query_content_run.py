#!/usr/bin/env python3
"""Freeze the exact C source plus a small query-content overlay; gate short continuation."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path('/cluster/home/zzy/D-FINE/desired_results/visdroen_g5_queryselection')
OVERLAY = (
    'src/zoo/dfine/boundary_score.py', 'tools/train_query_content.py',
    'tools/preflight_query_content.py', 'tools/prepare_query_content_run.py',
    'slurm_files/run_g5_query_content.slurm', 'tests/test_query_content_model.py',
    'tests/test_query_content_training.py', 'tests/test_query_content_experiment.py',
    'docs/query_improve_research/g5_c_query_content_and_shared_evidence_plan_20261119.md',
    'docs/query_improve_research/implementation_progress_20261119.md',
    'docs/query_improve_research/oom_fix_and_rerun_20261120.md',
)


def paired_decision(initial, status):
    if status.get('status') != 'completed' or status.get('optimizer_updates') != 300:
        raise ValueError('Frozen probe must complete exactly 300 effective updates')
    if not 0 <= status.get('disabled_max_metric_deviation', float('inf')) <= 1e-5:
        raise ValueError('Disabling content must recover frozen C validation metrics')
    before, after = initial['coco_eval_bbox'], status['metrics']['coco_eval_bbox']
    if len(before) != 12 or len(after) != 12:
        raise ValueError('Expected all 12 COCO metrics')
    import math
    if not all(math.isfinite(v) for v in before + after):
        raise ValueError('Nonfinite probe metrics')
    changes = {name: 100 * (after[i] - before[i])
               for i, name in enumerate(('AP', 'AP50', 'AP75', 'APs'))}
    run_paired = changes['AP'] >= -1e-8 and (changes['AP75'] > 1e-8 or changes['APs'] > 1e-8)
    return dict(run_paired=run_paired, delta_percentage_points=changes,
                criterion='AP nondecreasing and AP75 or APs increasing; 300 updates; disabled C restored',
                reason='positive short-probe trend' if run_paired else 'insufficient validation trend; no paired continuation',
                interpretation='diagnostic gate only, not evidence of a stable research gain')


def paired_update_check(control, variant):
    completed = all(s.get('status') == 'completed' and s.get('completed_epochs') == 4
                    for s in (control, variant))
    counts = [s.get('optimizer_updates', 0) for s in (control, variant)]
    comparable = completed and counts[0] == counts[1] and counts[0] > 0
    return dict(comparable=comparable, c_control_updates=counts[0], query_content_updates=counts[1],
                reason='same four-epoch effective update budget' if comparable else
                       'incomplete groups or unequal effective updates; not a matched-budget comparison')


def prepare(output):
    checkpoint = ARCHIVE / 'results/c_boundary_score/best.pth'
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    base = yaml.safe_load((ARCHIVE / 'source/configs/c_boundary_score.yml').read_text())
    base.update(epochs=4, resume=None, tuning=None)
    base['train_dataloader']['total_batch_size'] = 16
    base['HGNetv2']['pretrained'] = False
    base['DFINEBoundaryScore'].update(query_conditioned=False, selection_penalty=0.)
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    shutil.copytree(ARCHIVE / 'source/src', source / 'src',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for relative in ('tools/train_boundary_query.py', 'tools/preflight_boundary_score.py'):
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ARCHIVE / 'source' / relative, destination)
    for relative in OVERLAY:
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    (source / 'configs').mkdir()
    configs = {}
    for name, enabled in [('c_control', False), ('query_content', True)]:
        config = copy.deepcopy(base)
        config['DFINEBoundaryScore']['use_query_content'] = enabled
        config['output_dir'] = str(output / 'results' / name)
        configs[name] = config
        (source / f'configs/{name}.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    left, right = copy.deepcopy(configs['c_control']), copy.deepcopy(configs['query_content'])
    for config in (left, right):
        config.pop('output_dir')
        config['DFINEBoundaryScore'].pop('use_query_content')
    if left != right:
        raise ValueError('Paired configurations differ beyond content switch and output path')
    (output / 'logs').mkdir()
    manifest = dict(checkpoint=str(checkpoint), checkpoint_weights='ema.module', source_archive=str(ARCHIVE),
                    source=str(source), overlay=list(OVERLAY), frozen_updates=300, paired_epochs=4,
                    groups_in_order=['capacity', 'frozen_probe', 'c_control', 'query_content'],
                    paired_condition='AP nondecreasing and AP75 or APs increasing in completed frozen probe',
                    total_batch_size=16, seed=0, max_simultaneous_gpus=8, pinned_nodes=[],
                    diagnostic_batch_size=1, diagnostic_image_size=640,
                    capacity_steps=2, capacity_image_size=800,
                    initialization='every group independently loads C EMA; fresh optimizer/scaler/EMA',
                    decoder_queries=300, encoder_pool=1200, g5_layers=6, ddf=0,
                    content_head='LN384, Linear384x32, GELU, zero Linear32x256; branch detach',
                    shared_sampling='C and content head only; G5 unchanged')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    pack = commands.add_parser('prepare')
    pack.add_argument('--output-dir', type=Path, required=True)
    gate = commands.add_parser('gate')
    gate.add_argument('--experiment-root', type=Path, required=True)
    finish = commands.add_parser('compare')
    finish.add_argument('--experiment-root', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output_dir.resolve())
    elif args.command == 'gate':
        directory = args.experiment_root / 'results/frozen_probe'
        decision = paired_decision(json.loads((directory / 'initial_metrics.json').read_text()),
                                   json.loads((directory / 'status.json').read_text()))
        (args.experiment_root / 'paired_decision.json').write_text(json.dumps(decision, indent=2) + '\n')
        print(json.dumps(decision))
        sys.exit(0 if decision['run_paired'] else 3)
    else:
        statuses = [json.loads((args.experiment_root / f'results/{name}/status.json').read_text())
                    for name in ('c_control', 'query_content')]
        result = paired_update_check(*statuses)
        result['last_metrics'] = {name: status['metrics'] for name, status in
                                  zip(('c_control', 'query_content'), statuses)}
        result['best_by_ap'] = {}
        for name in ('c_control', 'query_content'):
            records = [json.loads(line) for line in
                       (args.experiment_root / f'results/{name}/metrics.jsonl').read_text().splitlines()]
            best = max(records, key=lambda r: r['metrics']['coco_eval_bbox'][0])
            result['best_by_ap'][name] = dict(epoch=best['epoch'], metrics=best['metrics'])
        (args.experiment_root / 'paired_comparison.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result))
        sys.exit(0 if result['comparable'] else 4)


if __name__ == '__main__':
    main()
