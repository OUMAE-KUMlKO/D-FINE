#!/usr/bin/env python3
"""Prepare and assess a one-epoch G5 update intervention from the same trained B."""
import argparse
import json
import math
from pathlib import Path
import shutil
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_query_content_ablation import METRIC_TOLERANCE, metric_vector

GROUPS = ('frozen', 'trainable')
SOURCE_PARENT = ROOT / 'output/g5_joint_amp_probe_22370_20261122/source'
CHECKPOINT = ROOT / 'output/g5_frozen_frontend_joint_seed2_20261120/results/c_frontend_content/last.pth'
INITIAL_ABLATION = ROOT / 'output/g5_content_before_after_22370_20261122/before.json'
OVERLAY = ('tools/train_query_content.py', 'tools/prepare_g5_freeze_pair.py',
           'tools/evaluate_query_content_ablation.py',
           'tests/test_g5_freeze_pair_training.py', 'tests/test_g5_freeze_pair_experiment.py',
           'slurm_files/run_g5_freeze_pair.slurm',
           'docs/query_improve_research/content_g5_freeze_pair_plan_20261122.md')


def delta(after, before):
    values = [100 * (a - b) for a, b in zip(metric_vector(after), metric_vector(before))]
    return dict(zip(('AP', 'AP50', 'AP75', 'APs', 'APm', 'APl'), values[:6]), all_12=values)


def subtract_delta(after, before):
    values = [a - b for a, b in zip(after['all_12'], before['all_12'])]
    return dict(zip(('AP', 'AP50', 'AP75', 'APs', 'APm', 'APl'), values[:6]), all_12=values)


def ablation_passed(report):
    return all(report.get(key) is True for key in ('passed', 'enabled_matches_checkpoint',
        'all_selected_indices_equal', 'all_reference_boxes_equal', 'all_candidate_logits_equal')) \
        and report.get('unique_images') == 548


def metrics_equal(actual, expected):
    return max(abs(a-b) for a, b in zip(metric_vector(actual), metric_vector(expected))) <= METRIC_TOLERANCE


def compare_runs(manifest, initials, statuses, traces, ablations, initial_ablation):
    reasons = []
    if not (manifest.get('seed') == 2 and manifest.get('epochs_per_group') == 1
            and manifest.get('expected_updates_per_group') == 404):
        reasons.append('Unexpected paired protocol')
    try:
        if not ablation_passed(initial_ablation) or not metrics_equal(
                initial_ablation['enabled_metrics'], manifest['expected_initial_metrics']):
            reasons.append('Initial ablation does not reproduce the common checkpoint')
        for group in GROUPS:
            status = statuses[group]
            expected = dict(status='completed', mode='g5_pair', g5_update=group,
                content_supervision='all', completed_epochs=1, total_batch_size=16,
                optimizer_updates=404, attempted_updates=404, ema_updates=404, skipped_updates=0,
                amp_init_scale=512, bn_policy='eval_both', gradient_scope='native_all_parameters',
                fixed_state_unchanged=True, g5_state_unchanged=group == 'frozen')
            mismatch = [key for key, value in expected.items() if status.get(key) != value]
            if mismatch:
                reasons.append(f'{group}: protocol/state mismatch: {mismatch}')
            if not metrics_equal(initials[group], manifest['expected_initial_metrics']):
                reasons.append(f'{group}: initial twelve metrics mismatch')
            report = ablations[group]
            if not ablation_passed(report) or not metrics_equal(report['enabled_metrics'], status['metrics']):
                reasons.append(f'{group}: final inference audit or checkpoint metrics mismatch')
            metric_vector(report['disabled_metrics'])
            ranks = traces[group]
            if len(ranks) != 8 or any(len(rows) != 404 for rows in ranks):
                reasons.append(f'{group}: incomplete per-rank trace')
                continue
            for rank, rows in enumerate(ranks):
                for step, row in enumerate(rows):
                    valid = (row.get('rank') == rank and row.get('step') == step
                        and row.get('optimizer_updated') is True
                        and row.get('optimizer_updates') == row.get('ema_updates') == step+1
                        and row.get('skipped_updates') == 0 and row.get('nonfinite_gradients') == [])
                    valid = valid and all(isinstance(row.get(key), (float, int))
                        and math.isfinite(row[key]) for key in ('loss', 'grad_norm'))
                    if not valid:
                        reasons.append(f'{group}: invalid update/gradient trace at rank{rank}/step{step}')
                        break
        data_equal = all(len(a) == len(b) == 404 and all(
            (x.get('image_ids'), x.get('input_hw')) == (y.get('image_ids'), y.get('input_hw'))
            for x, y in zip(a, b)) for a, b in zip(traces['frozen'], traces['trainable']))
        if not data_equal:
            reasons.append('Different per-rank image order or input sizes')
    except (KeyError, ValueError, TypeError) as error:
        reasons.append(f'Incomplete or invalid evidence: {error}')
    result = dict(comparable=not reasons, reasons=reasons,
                  interpretation='Same B initial EMA; only G5 optimizer learning rates differ. '
                  'Both compute native gradients and freeze BN statistics. One seed, one epoch.',
                  delta_units='percentage points')
    if reasons:
        return result
    initial_gain = delta(initial_ablation['enabled_metrics'], initial_ablation['disabled_metrics'])
    groups = {}
    for group in GROUPS:
        report = ablations[group]
        gain = delta(report['enabled_metrics'], report['disabled_metrics'])
        groups[group] = dict(enabled_metrics=report['enabled_metrics'], disabled_metrics=report['disabled_metrics'],
            content_gain=gain, content_gain_change=subtract_delta(gain, initial_gain),
            enabled_change=delta(report['enabled_metrics'], initial_ablation['enabled_metrics']),
            disabled_change=delta(report['disabled_metrics'], initial_ablation['disabled_metrics']))
    result.update(initial_content_gain=initial_gain, groups=groups,
        all_8ranks_404steps_image_order_and_sizes_equal=True,
        trainable_minus_frozen=dict(
            enabled_metrics=delta(groups['trainable']['enabled_metrics'], groups['frozen']['enabled_metrics']),
            disabled_metrics=delta(groups['trainable']['disabled_metrics'], groups['frozen']['disabled_metrics']),
            content_gain_change=subtract_delta(groups['trainable']['content_gain_change'],
                                               groups['frozen']['content_gain_change'])))
    return result


def prepare(output):
    import torch
    checkpoint = torch.load(CHECKPOINT, map_location='cpu')
    if checkpoint.get('epoch') != 4 or checkpoint.get('frozen_g5_unchanged') is not True:
        raise ValueError('Expected seed2 frozen-G5 B fifth-epoch checkpoint')
    state = checkpoint['ema']['module']
    if not any(name.startswith('frontend.content_head.') for name in state):
        raise ValueError('The shared trained B content head is missing')
    initial = json.loads(INITIAL_ABLATION.read_text())
    if not (ablation_passed(initial) and Path(initial['checkpoint']).resolve() == CHECKPOINT.resolve()
            and metrics_equal(initial['enabled_metrics'], checkpoint['metrics'])):
        raise ValueError('The existing initial switch ablation does not match the shared checkpoint')
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    shutil.copytree(SOURCE_PARENT, source, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    config = yaml.safe_load((source / 'configs/c_frontend_content.yml').read_text())
    for group in GROUPS:
        config.update(epochs=1, seed=2, controlled_seed=2, resume=None, tuning=None,
                      output_dir=str(output / 'results' / group))
        config['optimizer']['lr'] = 0. if group == 'frozen' else 2.5e-5
        config['optimizer']['params'][0]['lr'] = 0. if group == 'frozen' else 1e-5
        (source / f'configs/{group}.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    for name in OVERLAY:
        destination = source / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    shutil.copy2(INITIAL_ABLATION, output / 'initial_ablation.json')
    manifest = dict(checkpoint=str(CHECKPOINT), checkpoint_weights='ema.module',
        source_parent=str(SOURCE_PARENT), source=str(source), initial_ablation_source=str(INITIAL_ABLATION),
        expected_initial_metrics=checkpoint['metrics'], groups_in_order=list(GROUPS),
        seed=2, model_init_seed=2, data_seed=2, epochs_per_group=1, expected_updates_per_group=404,
        total_batch_size=16, validation_total_batch_size=32, amp_init_scale=512,
        mode='g5_pair', bn_policy='eval_both', gradient_scope='native_all_parameters',
        common_checkpoint_for_all_groups=True, full_ema_state_tensors=len(state),
        frozen_method='native requires_grad retained; backbone/g5 optimizer lr=0',
        ema=dict(scope='full_model', decay=.999, warmups=0, fixed_state='exact copy'),
        optimizer=dict(name='AdamW', backbone_lr=1e-5, g5_lr=2.5e-5, frozen_g5_lr=0.,
                       frontend_lr=1e-3, content_head_lr=1e-3, weight_decay=1.25e-4,
                       norm_weight_decay=0., clip_max_norm=.1),
        initialization='Same complete trained B EMA; fresh optimizer/scaler/EMA per case',
        content_alpha=1., scale_conditioning=False, decoder_queries=300, encoder_pool=1200,
        g5_layers=6, ddf=0, max_simultaneous_gpus=8, pinned_nodes=[],
        preflight=dict(mode='g5_pair_capacity', groups=list(GROUPS), image_size=800, updates=2),
        primary_comparison='Difference in change of within-checkpoint content ON-OFF gain',
        overlay=list(OVERLAY))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(output=str(output), checkpoint=str(CHECKPOINT),
                         initial_ap=checkpoint['metrics']['coco_eval_bbox'][0]*100)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare').add_argument('--output-dir', required=True, type=Path)
    sub.add_parser('compare').add_argument('--experiment-root', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output_dir.resolve())
        return
    root = args.experiment_root
    read = lambda path: json.loads(path.read_text())
    manifest = read(root / 'manifest.json')
    initials, statuses, traces, ablations = {}, {}, {}, {}
    for group in GROUPS:
        directory = root / 'results' / group
        initials[group] = read(directory / 'initial_metrics.json')
        statuses[group] = read(directory / 'status.json')
        traces[group] = [[json.loads(line) for line in
            (directory / f'pair_trace_rank{rank}.jsonl').read_text().splitlines()] for rank in range(8)]
        ablations[group] = read(root / 'ablation' / f'{group}.json')
    result = compare_runs(manifest, initials, statuses, traces, ablations, read(root / 'initial_ablation.json'))
    (root / 'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)
    sys.exit(0 if result['comparable'] else 4)


if __name__ == '__main__':
    main()
