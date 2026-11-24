#!/usr/bin/env python3
"""Add the missing one-epoch score-only C control for the completed B run."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_query_content_ablation import metric_vector
from tools.prepare_g5_freeze_pair import delta, metrics_equal, subtract_delta

B_ROOT = ROOT / 'output/g5_content_g5_freeze_pair_seed2_20261122'
C_CHECKPOINT = ROOT / 'output/g5_frozen_frontend_joint_seed2_20261120/results/c_frontend/last.pth'
OVERLAY = ('tools/train_query_content.py', 'tools/prepare_g5_c_control.py',
           'tests/test_g5_c_control_training.py', 'tests/test_g5_c_control_experiment.py',
           'slurm_files/run_g5_c_control.slurm',
           'docs/query_improve_research/content_c_one_epoch_control_plan_20261122.md')


def make_c_config(b_config, output_dir):
    config = deepcopy(b_config)
    config['DFINEBoundaryScore'].update(use_query_content=False, content_query_conditioned=False)
    config['output_dir'] = str(output_dir)
    return config


def compare_runs(manifest, initials, statuses, traces):
    reasons = []
    if not (manifest.get('common_g5_initial_equal') is True and manifest.get('seed') == 2
            and manifest.get('epochs') == 1 and manifest.get('expected_updates') == 404):
        reasons.append('Shared G5 initial state or training protocol mismatch')
    try:
        for group in ('C', 'B'):
            status = statuses[group]
            expected = dict(status='completed', mode='g5_pair', g5_update='trainable',
                content_supervision='all', completed_epochs=1, total_batch_size=16,
                optimizer_updates=404, attempted_updates=404, ema_updates=404, skipped_updates=0,
                amp_init_scale=512, bn_policy='eval_both', gradient_scope='native_all_parameters',
                fixed_state_unchanged=True, g5_state_unchanged=False)
            bad = [key for key, value in expected.items() if status.get(key) != value]
            if bad:
                reasons.append(f'{group}: protocol/state mismatch: {bad}')
            if status.get('score_only_control', False) is not (group == 'C'):
                reasons.append(f'{group}: incorrect content-head treatment')
            if group == 'C' and status.get('content_head_lr', 'missing') is not None:
                reasons.append('C: content-head learning rate must be absent')
            if not metrics_equal(initials[group], manifest['expected_initial_metrics'][group]):
                reasons.append(f'{group}: own initial twelve metrics do not reproduce')
            metric_vector(status['metrics'])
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
                    valid = valid and all(isinstance(row.get(key), (int, float)) and math.isfinite(row[key])
                                          for key in ('loss', 'grad_norm'))
                    if not valid:
                        reasons.append(f'{group}: invalid update/gradient rank{rank}/step{step}')
                        break
        data_equal = len(traces['C']) == len(traces['B']) == 8 and all(
            len(a) == len(b) == 404 and all(
                (x.get('image_ids'), x.get('input_hw')) == (y.get('image_ids'), y.get('input_hw'))
                for x, y in zip(a, b)) for a, b in zip(traces['C'], traces['B']))
        if not data_equal:
            reasons.append('C and B have different image order or input sizes')
    except (KeyError, ValueError, TypeError) as error:
        reasons.append(f'Missing or invalid evidence: {error}')
    result = dict(comparable=not reasons, reasons=reasons, delta_units='percentage points',
        interpretation='C and B continue from their own trained fifth-epoch EMA, with identical '
        'G5 initial state and one additional epoch under the 22420 protocol. B is the trained '
        'content model, not its inference-time content-OFF ablation.')
    if reasons:
        return result
    final = {group: statuses[group]['metrics'] for group in ('C', 'B')}
    initial_gap = delta(initials['B'], initials['C'])
    final_gap = delta(final['B'], final['C'])
    result.update(initial_metrics=initials, final_metrics=final,
        initial_B_minus_C=initial_gap, final_B_minus_C=final_gap,
        change_in_B_advantage=subtract_delta(final_gap, initial_gap),
        own_initial_to_final={group: delta(final[group], initials[group]) for group in ('C', 'B')},
        all_8ranks_404steps_image_order_and_sizes_equal=True,
        optimizer_updates={'C': 404, 'B': 404}, metric_source='last_epoch_ema.module')
    return result


def prepare(output):
    import torch
    read = lambda path: json.loads(path.read_text())
    reference = read(B_ROOT / 'manifest.json')
    if read(B_ROOT / 'comparison.json').get('comparable') is not True:
        raise ValueError('The existing B experiment did not pass its paired protocol')
    b_checkpoint = Path(reference['checkpoint'])
    c = torch.load(C_CHECKPOINT, map_location='cpu')
    b = torch.load(b_checkpoint, map_location='cpu')
    for group, checkpoint in (('C', c), ('B', b)):
        if checkpoint.get('epoch') != 4 or checkpoint.get('frozen_g5_unchanged') is not True:
            raise ValueError(f'{group}: expected fifth-epoch frozen-G5 EMA')
        metric_vector(checkpoint['metrics'])
    c_state, b_state = c['ema']['module'], b['ema']['module']
    b_content = {key for key in b_state if key.startswith('frontend.content_head.')}
    if not b_content or set(c_state) != set(b_state) - b_content:
        raise ValueError('Expected C state without the B content head')
    g5_keys = [key for key in c_state if not key.startswith('frontend.')]
    if not g5_keys or any(not torch.equal(c_state[key], b_state[key]) for key in g5_keys):
        raise ValueError('C/B initial G5 states differ')
    b_initial = read(B_ROOT / 'results/trainable/initial_metrics.json')
    if not metrics_equal(b_initial, b['metrics']):
        raise ValueError('The completed B run used different initial metrics')
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    shutil.copytree(B_ROOT / 'source', source, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    config = make_c_config(yaml.safe_load((source / 'configs/trainable.yml').read_text()),
                           output / 'results/c_frontend')
    (source / 'configs/c_control.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    for name in OVERLAY:
        destination = source / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    manifest = dict(checkpoint=str(C_CHECKPOINT), checkpoint_weights='ema.module',
        b_initial_checkpoint=str(b_checkpoint), b_reference_root=str(B_ROOT), b_reference_job=22420,
        source_parent=str(B_ROOT / 'source'), source=str(source),
        expected_initial_metrics={'C': c['metrics'], 'B': b['metrics']},
        common_g5_initial_equal=True, common_g5_tensors=len(g5_keys),
        c_has_content_head=False, b_has_content_head=True,
        seed=2, model_init_seed=2, data_seed=2, epochs=1, expected_updates=404,
        total_batch_size=16, validation_total_batch_size=32, amp_init_scale=512,
        bn_policy='eval_both', gradient_scope='native_all_parameters', g5_update='trainable',
        mode='g5_pair', score_only_control=True, ema=reference['ema'], optimizer=reference['optimizer'],
        initialization='Own trained C fifth-epoch EMA; fresh optimizer/scaler/full-model EMA',
        comparison='Final trained B minus C, and change from initial B minus C',
        decoder_queries=300, encoder_pool=1200, g5_layers=6, ddf=0,
        max_simultaneous_gpus=8, pinned_nodes=[],
        preflight=dict(mode='g5_pair_capacity', image_size=800, updates=2), overlay=list(OVERLAY))
    manifest['optimizer']['content_head_lr'] = None
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(output=str(output), common_g5_initial_equal=True,
                         C_initial_AP=c['metrics']['coco_eval_bbox'][0]*100,
                         B_initial_AP=b['metrics']['coco_eval_bbox'][0]*100)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare').add_argument('--output-dir', type=Path, required=True)
    sub.add_parser('compare').add_argument('--experiment-root', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output_dir.resolve())
        return
    root = args.experiment_root
    read = lambda path: json.loads(path.read_text())
    manifest = read(root / 'manifest.json')
    directories = {'C': root / 'results/c_frontend',
                   'B': Path(manifest['b_reference_root']) / 'results/trainable'}
    initials = {group: read(path / 'initial_metrics.json') for group, path in directories.items()}
    statuses = {group: read(path / 'status.json') for group, path in directories.items()}
    traces = {group: [[json.loads(line) for line in (path / f'pair_trace_rank{rank}.jsonl').read_text().splitlines()]
                     for rank in range(8)] for group, path in directories.items()}
    result = compare_runs(manifest, initials, statuses, traces)
    (root / 'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)
    sys.exit(0 if result['comparable'] else 4)


if __name__ == '__main__':
    main()
