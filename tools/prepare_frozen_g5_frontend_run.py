#!/usr/bin/env python3
"""Freeze sources and compare fresh frontends trained on the specified frozen G5."""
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
CHECKPOINT = Path('/cluster/home/zzy/D-FINE/desired_results/desired_results_12floor/'
                  'visdrone_g5_no_distill_6gpu_20261019_232603/results/best_stg2.pth')
GROUPS = ('c_frontend', 'c_frontend_content')
EXTRAS = (
    'tools/prepare_frozen_g5_frontend_run.py', 'tools/preflight_frozen_g5_frontend.py',
    'slurm_files/run_frozen_g5_frontend.slurm', 'tests/test_frozen_g5_experiment.py',
    'tests/test_shared_query_evidence.py', 'tests/test_frozen_g5_training.py',
    'docs/query_improve_research/frozen_g5_frontend_joint_plan_20261120.md',
)


def build_group_configs(base_config, output):
    configs = {}
    for name, content in zip(GROUPS, (False, True)):
        config = copy.deepcopy(base_config)
        config.update(epochs=5, resume=None, tuning=None)
        config['HGNetv2']['pretrained'] = False
        config['train_dataloader']['total_batch_size'] = 16
        # Explicit keys prevent the archived loader retaining another group's defaults.
        config['DFINEBoundaryScore'].update(
            query_conditioned=False, selection_penalty=0., use_query_content=content,
            content_query_conditioned=content, detach_content_evidence=not content)
        config['output_dir'] = str(output / 'results' / name)
        configs[name] = config
    return configs


def compare_runs(initials, statuses, records):
    reasons = []
    counts = []
    vectors = []
    for name in GROUPS:
        status = statuses[name]
        count = status.get('optimizer_updates')
        counts.append(count)
        if not (status.get('status') == 'completed' and status.get('mode') == 'frontend_joint'
                and status.get('completed_epochs') == 5 and isinstance(count, int) and count > 0
                and status.get('attempted_updates') == count and status.get('skipped_updates') == 0
                and status.get('total_batch_size') == 16 and status.get('content_supervision') == 'all'
                and status.get('frozen_g5_unchanged') is True):
            reasons.append(f'{name}: incomplete protocol, skipped updates or changed frozen G5')
        if [record.get('epoch') for record in records[name]] != list(range(5)):
            reasons.append(f'{name}: expected all five epoch EMA evaluations')
        vectors.extend([initials[name].get('coco_eval_bbox', []),
                        status.get('metrics', {}).get('coco_eval_bbox', [])])
        vectors.extend(record.get('metrics', {}).get('coco_eval_bbox', []) for record in records[name])
    if counts[0] != counts[1]:
        reasons.append('unequal effective optimizer update budgets')
    if any(len(vector) != 12 or not all(math.isfinite(value) for value in vector)
           for vector in vectors):
        reasons.append('expected twelve finite values in every COCO metric vector')
    initial_vectors = [initials[name].get('coco_eval_bbox', []) for name in GROUPS]
    if any(abs(left - right) > 1e-8 for left, right in zip(*initial_vectors)):
        reasons.append('initial metrics differ across groups')
    result = dict(comparable=not reasons, reasons=reasons,
                  optimizer_updates=dict(zip(GROUPS, counts)))
    if reasons:
        return result

    def delta(after, before):
        values = [100 * (left - right) for left, right in
                  zip(after['coco_eval_bbox'], before['coco_eval_bbox'])]
        return dict(zip(('AP', 'AP50', 'AP75', 'APs'), values[:4]), all_12=values)

    last = {name: statuses[name]['metrics'] for name in GROUPS}
    best = {name: max(records[name], key=lambda record: record['metrics']['coco_eval_bbox'][0])
            for name in GROUPS}
    result.update(
        initial_metrics=initials, last_metrics=last, metric_source='EMA',
        best_ema={name: dict(epoch=best[name]['epoch'], metrics=best[name]['metrics']) for name in GROUPS},
        last_vs_initial={name: delta(last[name], initials[name]) for name in GROUPS},
        best_ema_vs_initial={name: delta(best[name]['metrics'], initials[name]) for name in GROUPS},
        last_content_vs_frontend=delta(last[GROUPS[1]], last[GROUPS[0]]),
        best_ema_content_vs_frontend=delta(best[GROUPS[1]]['metrics'], best[GROUPS[0]]['metrics']),
        delta_units='percentage points',
        interpretation='Single-seed five-epoch comparison using the same specified G5 and fresh '
                       'frontends. Initial metrics are measured, not inherited from old C. '
                       'Differences from old C results cannot be attributed to the content head alone.')
    return result


def ablation_gate(report):
    checks = ('passed', 'enabled_matches_checkpoint', 'all_selected_indices_equal',
              'all_reference_boxes_equal', 'all_candidate_logits_equal')
    reasons = [key + ' is not true' for key in checks if report.get(key) is not True]
    delta = {key: report.get('enabled_minus_disabled', {}).get(key)
             for key in ('AP', 'AP50', 'AP75', 'APs')}
    finite = all(isinstance(value, (int, float)) and math.isfinite(value)
                 for value in delta.values())
    if not finite:
        reasons.append('expected four finite metric changes')
    elif not (delta['AP'] > 0 and (delta['AP75'] > 0 or delta['APs'] > 0)):
        reasons.append('content must improve AP and at least one of AP75 or APs')
    return dict(run_seed_repeat=not reasons,
                reason='; '.join(reasons) if reasons else 'audited positive content effect',
                delta_percentage_points=delta if finite else None)


def prepare(output, seed=0):
    from tools.prepare_query_content_run import prepare as prepare_base
    if not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer between 0 and 2**32-1')
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    prepare_base(output)
    source = output / 'source'
    base = yaml.safe_load((source / 'configs/c_control.yml').read_text())
    configs = build_group_configs(base, output)
    for alias, name in zip(('c_control', 'query_content'), GROUPS):
        configs[alias] = copy.deepcopy(configs[name])
        configs[alias]['output_dir'] = str(output / 'results' / alias)
    for name, config in configs.items():
        (source / f'configs/{name}.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    for relative in EXTRAS:
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    manifest_path = output / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for key in ('frozen_updates', 'paired_epochs', 'paired_condition', 'expected_initial_ap',
                'initial_ap_tolerance', 'capacity_steps', 'capacity_image_size',
                'diagnostic_batch_size', 'diagnostic_image_size'):
        manifest.pop(key, None)
    manifest.update(
        checkpoint=str(CHECKPOINT), checkpoint_weights='ema.module',
        initialization='specified G5 EMA only; freshly initialized frontend and content head; fresh optimizer/scaler/EMA',
        groups_in_order=list(GROUPS), modes={name: 'frontend_joint' for name in GROUPS},
        epochs_per_group=5, total_batch_size=16, seed=seed, model_init_seed=seed,
        max_simultaneous_gpus=8, pinned_nodes=[],
        content_supervision={name: 'all' for name in GROUPS},
        content_query_conditioned=dict(zip(GROUPS, (False, True))),
        detach_content_evidence=dict(zip(GROUPS, (True, False))),
        frozen_modules=['backbone', 'encoder', 'decoder', 'refiner'],
        trainable_modules=['frontend'], frozen_g5_requires_bitwise_equality=True,
        initial_metric_requirement='all 12 finite metrics equal across groups; record measured AP',
        content_head='query-conditioned content head with zero output projection; selected evidence '
                     'retains gradients; original query and reference boxes remain detached',
        shared_sampling='C scoring and content head share one boundary sample; G5 remains unchanged',
        optimizer=dict(name='AdamW', frontend_lr=1e-3, weight_decay=1.25e-4,
                       norm_weight_decay=0., clip_max_norm=.1),
        ema=dict(decay=.999, warmups=0, trainable_frontend_only=True),
        overlay=manifest['overlay'] + list(EXTRAS),
        preflight=dict(config='configs/c_frontend_content.yml', control_config='configs/c_frontend.yml',
                       required_before_training=True, gpus=1, batch_size=2, image_size=800, amp_updates=3),
        interpretation='This is a fresh-frontend comparison on the specified G5, not continuation '
                       'from old C. Old C AP 29.701146 is not an initial equivalence target.')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    pack = commands.add_parser('prepare')
    pack.add_argument('--output-dir', required=True, type=Path)
    pack.add_argument('--seed', type=int, default=0)
    compare = commands.add_parser('compare')
    compare.add_argument('--experiment-root', required=True, type=Path)
    gate = commands.add_parser('ablation-gate')
    gate.add_argument('--ablation-report', required=True, type=Path)
    gate.add_argument('--output-file', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output_dir.resolve(), seed=args.seed)
    elif args.command == 'ablation-gate':
        result = ablation_gate(json.loads(args.ablation_report.read_text()))
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        args.output_file.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(json.dumps(result, allow_nan=False), flush=True)
        sys.exit(0 if result['run_seed_repeat'] else 3)
    else:
        initials, statuses, records = {}, {}, {}
        for name in GROUPS:
            directory = args.experiment_root / 'results' / name
            initials[name] = json.loads((directory / 'initial_metrics.json').read_text())
            statuses[name] = json.loads((directory / 'status.json').read_text())
            records[name] = [json.loads(line) for line in (directory / 'metrics.jsonl').read_text().splitlines()]
        result = compare_runs(initials, statuses, records)
        (args.experiment_root / 'frontend_comparison.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)
        sys.exit(0 if result['comparable'] else 4)


if __name__ == '__main__':
    main()
