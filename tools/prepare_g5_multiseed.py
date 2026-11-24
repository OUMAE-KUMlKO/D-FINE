#!/usr/bin/env python3
"""Freeze and compare three paired seeds at three fixed continuation epochs."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import statistics
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_query_content_ablation import metric_vector
from tools.prepare_g5_freeze_pair import delta, metrics_equal, subtract_delta
from tools.prepare_g5_c_control import make_c_config

SOURCE_PARENT = ROOT / 'output/g5_c_one_epoch_control_seed2_20261122_r1/source'
PARENTS = {0: ROOT / 'output/g5_frozen_frontend_joint_20261120',
           1: ROOT / 'output/g5_frozen_frontend_joint_seed1_20261120',
           2: ROOT / 'output/g5_frozen_frontend_joint_seed2_20261120'}
OVERLAY = ('tools/train_query_content.py', 'tools/prepare_g5_multiseed.py',
           'tests/test_g5_multiseed_training.py', 'tests/test_g5_multiseed_experiment.py',
           'slurm_files/run_g5_multiseed.slurm',
           'docs/query_improve_research/content_joint_three_seed_3ep_plan_20261122.md')
NAMES = ('AP', 'AP50', 'AP75', 'APs', 'APm', 'APl')


def compare_seed(manifest, seed, initials, statuses, records, traces):
    reasons = []
    if not (manifest.get('epochs') == 3 and manifest.get('updates_per_epoch') == 404
            and seed in manifest.get('seeds', [])
            and manifest.get('common_g5_initial_equal', {}).get(str(seed)) is True):
        reasons.append('Invalid seed, budget or common G5 initial state')
    try:
        for group in ('C', 'B'):
            status = statuses[group]
            expected = dict(status='completed', mode='g5_pair', g5_update='trainable',
                content_supervision='all', completed_epochs=3, total_batch_size=16,
                optimizer_updates=1212, attempted_updates=1212, ema_updates=1212, skipped_updates=0,
                amp_init_scale=512, bn_policy='eval_both', gradient_scope='native_all_parameters',
                fixed_state_unchanged=True, g5_state_unchanged=False, multi_seed_repeat=True,
                training_seed=seed, planned_epochs=3)
            bad = [key for key, value in expected.items() if status.get(key) != value]
            if bad:
                reasons.append(f'{group}: protocol/state mismatch: {bad}')
            if status.get('score_only_control', False) is not (group == 'C'):
                reasons.append(f'{group}: wrong content-head treatment')
            if group == 'C' and status.get('content_head_lr', 'missing') is not None:
                reasons.append('C: content-head learning rate must be absent')
            if not metrics_equal(initials[group], manifest['expected_initial_metrics'][str(seed)][group]):
                reasons.append(f'{group}: own initial twelve metrics mismatch')
            rows = records[group]
            if [row.get('epoch') for row in rows] != [0, 1, 2]:
                reasons.append(f'{group}: expected all three fixed epoch records')
            for epoch, row in enumerate(rows):
                metric_vector(row['metrics'])
                fields = dict(completed_epochs=epoch+1, actual_updates=404, skipped_updates=0,
                    total_actual_updates=404*(epoch+1), total_skipped_updates=0,
                    attempted_updates=404*(epoch+1), ema_updates=404*(epoch+1),
                    fixed_state_unchanged=True, g5_state_unchanged=False)
                if any(row.get(k) != v for k, v in fields.items()):
                    reasons.append(f'{group}: invalid epoch{epoch+1} budget/state')
            if not rows or not metrics_equal(status['metrics'], rows[-1]['metrics']):
                reasons.append(f'{group}: final metrics differ from epoch record')
            ranks = traces[group]
            if len(ranks) != 8 or any(len(rows) != 1212 for rows in ranks):
                reasons.append(f'{group}: incomplete per-rank trace')
                continue
            for rank, rows in enumerate(ranks):
                for index, row in enumerate(rows):
                    valid = (row.get('rank') == rank and row.get('epoch') == index//404
                        and row.get('step') == index%404 and row.get('attempt') == index+1
                        and row.get('optimizer_updated') is True
                        and row.get('optimizer_updates') == row.get('ema_updates') == index+1
                        and row.get('skipped_updates') == 0 and row.get('nonfinite_gradients') == [])
                    valid = valid and all(isinstance(row.get(k), (int, float)) and math.isfinite(row[k])
                                          for k in ('loss', 'grad_norm'))
                    if not valid:
                        reasons.append(f'{group}: invalid trace rank{rank}/attempt{index+1}')
                        break
        equal = len(traces['C']) == len(traces['B']) == 8 and all(
            len(a) == len(b) == 1212 and all(
                (x.get('image_ids'), x.get('input_hw')) == (y.get('image_ids'), y.get('input_hw'))
                for x, y in zip(a, b)) for a, b in zip(traces['C'], traces['B']))
        if not equal:
            reasons.append('Different C/B per-rank image order or input sizes')
    except (KeyError, ValueError, TypeError) as error:
        reasons.append(f'Missing or invalid evidence: {error}')
    result = dict(seed=seed, comparable=not reasons, reasons=reasons, primary_epoch=3,
                  delta_units='percentage points', metric_source='same_epoch_ema')
    if reasons:
        return result
    initial_gap = delta(initials['B'], initials['C'])
    epochs = []
    for epoch in range(3):
        metrics = {g: records[g][epoch]['metrics'] for g in ('C', 'B')}
        gap = delta(metrics['B'], metrics['C'])
        epochs.append(dict(completed_epochs=epoch+1, metrics=metrics, B_minus_C=gap,
            change_in_B_advantage=subtract_delta(gap, initial_gap),
            own_initial_to_epoch={g: delta(metrics[g], initials[g]) for g in ('C', 'B')}))
    result.update(initial_metrics=initials, initial_B_minus_C=initial_gap, epochs=epochs,
                  all_8ranks_1212steps_image_order_and_sizes_equal=True)
    return result


def summarize(reports):
    reasons = []
    if set(reports) != {'0', '1', '2'}:
        reasons.append('All three prespecified seeds are required')
    for key, report in reports.items():
        if report.get('comparable') is not True or str(report.get('seed')) != key:
            reasons.append(f'seed{key}: protocol comparison failed')
        if [row.get('completed_epochs') for row in report.get('epochs', [])] != [1, 2, 3]:
            reasons.append(f'seed{key}: incomplete fixed epoch results')
    result = dict(comparable=not reasons, reasons=reasons, primary_epoch=3,
        seeds=[0, 1, 2], delta_units='percentage points',
        interpretation='Paired C/B differences at the same fixed epoch; sample standard '
                       'deviation across three training seeds is descriptive, not a significance test.')
    if reasons:
        return result
    epochs = []
    for epoch in range(3):
        gaps = {seed: reports[seed]['epochs'][epoch]['B_minus_C'] for seed in ('0', '1', '2')}
        vectors = [metric_vector({'coco_eval_bbox': gaps[seed]['all_12']}) for seed in ('0', '1', '2')]
        means = [statistics.mean(v[i] for v in vectors) for i in range(12)]
        deviations = [statistics.stdev(v[i] for v in vectors) for i in range(12)]
        epochs.append(dict(completed_epochs=epoch+1, per_seed_B_minus_C=gaps,
            mean_B_minus_C=dict(zip(NAMES, means[:6]), all_12=means),
            sample_std_B_minus_C=dict(zip(NAMES, deviations[:6]), all_12=deviations),
            positive_seed_counts={name: sum(v[i] > 0 for v in vectors) for i, name in enumerate(NAMES)}))
    result['epochs'] = epochs
    return result


def prepare(output):
    import torch
    checkpoints, expected, common = {}, {}, {}
    for seed, parent in PARENTS.items():
        checkpoints[str(seed)], expected[str(seed)] = {}, {}
        states = {}
        for group, directory in (('C', 'c_frontend'), ('B', 'c_frontend_content')):
            path = parent / 'results' / directory / 'last.pth'
            checkpoint = torch.load(path, map_location='cpu')
            if checkpoint.get('epoch') != 4 or checkpoint.get('frozen_g5_unchanged') is not True:
                raise ValueError(f'seed{seed}/{group}: expected fifth-epoch frozen-G5 EMA')
            metric_vector(checkpoint['metrics'])
            states[group] = checkpoint['ema']['module']
            checkpoints[str(seed)][group] = str(path)
            expected[str(seed)][group] = checkpoint['metrics']
        content = {k for k in states['B'] if k.startswith('frontend.content_head.')}
        if not content or set(states['C']) != set(states['B']) - content:
            raise ValueError(f'seed{seed}: content-head architecture mismatch')
        g5_keys = [key for key in states['C'] if not key.startswith('frontend.')]
        if not g5_keys or any(not torch.equal(states['C'][k], states['B'][k]) for k in g5_keys):
            raise ValueError(f'seed{seed}: different initial G5 state')
        common[str(seed)] = True
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    shutil.copytree(SOURCE_PARENT, source, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    base = yaml.safe_load((source / 'configs/trainable.yml').read_text())
    for seed in PARENTS:
        for group in ('C', 'B'):
            destination = output / 'results' / f'seed{seed}' / group
            config = make_c_config(base, destination) if group == 'C' else deepcopy(base)
            config.update(epochs=3, seed=seed, controlled_seed=seed, output_dir=str(destination),
                          resume=None, tuning=None)
            (source / f'configs/seed{seed}_{group}.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    for name in OVERLAY:
        destination = source / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    manifest = dict(source_parent=str(SOURCE_PARENT), source=str(source), checkpoints=checkpoints,
        checkpoint_weights='ema.module', expected_initial_metrics=expected,
        common_g5_initial_equal=common, seeds=[0, 1, 2], epochs=3, primary_epoch=3,
        updates_per_epoch=404, expected_updates_per_group=1212,
        groups_in_order=['C', 'B'], total_batch_size=16, validation_total_batch_size=32,
        model_init_and_data_seed='same as run seed', mode='g5_pair', multi_seed_repeat=True,
        g5_update='trainable', amp_init_scale=512, bn_policy='eval_both',
        gradient_scope='native_all_parameters',
        optimizer=dict(name='AdamW', backbone_lr=1e-5, g5_lr=2.5e-5, frontend_lr=1e-3,
                       content_head_lr_for_B=1e-3, weight_decay=1.25e-4,
                       norm_weight_decay=0., clip_max_norm=.1),
        ema=dict(scope='full_model', decay=.999, warmups=0, fixed_state='exact copy'),
        initialization='Each own fifth-epoch EMA; fresh optimizer/scaler/EMA for all six runs',
        evaluation='Each epoch; same-epoch paired differences; primary third epoch, no best selection',
        content_alpha=1., scale_conditioning=False, decoder_queries=300, encoder_pool=1200,
        g5_layers=6, ddf=0, max_simultaneous_gpus=8, pinned_nodes=[],
        preflight=dict(mode='g5_pair_capacity', updates=2, image_size=800, both_groups_before_training=True),
        overlay=list(OVERLAY))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(output=str(output), common_g5_initial_equal=common,
                         initial_AP={s:{g:v['coco_eval_bbox'][0]*100 for g,v in groups.items()}
                                     for s,groups in expected.items()})))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare').add_argument('--output-dir', type=Path, required=True)
    compare = sub.add_parser('compare')
    compare.add_argument('--experiment-root', type=Path, required=True)
    compare.add_argument('--seed', type=int, choices=(0, 1, 2), required=True)
    sub.add_parser('summarize').add_argument('--experiment-root', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output_dir.resolve())
        return
    root = args.experiment_root
    read = lambda path: json.loads(path.read_text())
    if args.command == 'compare':
        initials, statuses, records, traces = {}, {}, {}, {}
        for group in ('C', 'B'):
            directory = root / 'results' / f'seed{args.seed}' / group
            initials[group] = read(directory / 'initial_metrics.json')
            statuses[group] = read(directory / 'status.json')
            records[group] = [json.loads(line) for line in (directory / 'metrics.jsonl').read_text().splitlines()]
            traces[group] = [[json.loads(line) for line in (directory / f'pair_trace_rank{rank}.jsonl').read_text().splitlines()]
                             for rank in range(8)]
        result = compare_seed(read(root / 'manifest.json'), args.seed, initials, statuses, records, traces)
        path = root / f'seed{args.seed}_comparison.json'
    else:
        reports = {str(s): read(root / f'seed{s}_comparison.json') for s in range(3)
                   if (root / f'seed{s}_comparison.json').exists()}
        result = summarize(reports)
        path = root / 'three_seed_summary.json'
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(report=str(path), comparable=result['comparable'], reasons=result['reasons'])), flush=True)
    sys.exit(0 if result['comparable'] else 4)


if __name__ == '__main__':
    main()
