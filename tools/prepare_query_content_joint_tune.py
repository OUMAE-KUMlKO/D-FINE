#!/usr/bin/env python3
"""Freeze the seed2 paired G5 continuation and compare equal added budgets."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_query_content_ablation import metric_vector, METRIC_TOLERANCE

GROUPS = ('c_frontend', 'c_frontend_content')
PARENT = ROOT / 'output/g5_frozen_frontend_joint_seed2_20261120'
OVERLAY = (
    'tools/train_query_content.py', 'tools/evaluate_query_content_ablation.py',
    'tools/prepare_query_content_joint_tune.py',
    'tests/test_query_content_joint_tune.py', 'tests/test_query_content_joint_experiment.py',
    'slurm_files/run_query_content_joint_tune.slurm',
    'docs/query_improve_research/content_joint_tune_seed2_plan_20261121.md',
)


def delta(after, before):
    values = [100 * (a - b) for a, b in zip(metric_vector(after), metric_vector(before))]
    return dict(zip(('AP', 'AP50', 'AP75', 'APs', 'APm', 'APl'), values[:6]), all_12=values)


def compare_runs(manifest, initials, statuses, records):
    reasons, counts = [], []
    if manifest.get('common_g5_initial_equal') is not True:
        reasons.append('different G5 initial state')
    for name in GROUPS:
        status = statuses[name]
        count = status.get('optimizer_updates')
        counts.append(count)
        if not (status.get('status') == 'completed' and status.get('mode') == 'joint_tune'
                and status.get('content_supervision') == 'all'
                and status.get('completed_epochs') == 4 and status.get('total_batch_size') == 16
                and count == 1616 and status.get('attempted_updates') == count
                and status.get('skipped_updates') == 0):
            reasons.append(f'{name}: incomplete four-epoch budget or skipped updates')
        if [r.get('epoch') for r in records[name]] != list(range(4)):
            reasons.append(f'{name}: expected all four epoch evaluations')
        try:
            initial = metric_vector(initials[name])
            expected = metric_vector(manifest['expected_initial_metrics'][name])
            last = metric_vector(status.get('metrics', {}))
            for record in records[name]:
                metric_vector(record.get('metrics', {}))
            if max(abs(a-b) for a, b in zip(initial, expected)) > METRIC_TOLERANCE:
                reasons.append(f'{name}: own checkpoint initial metrics do not reproduce')
            if records[name] and last != metric_vector(records[name][-1]['metrics']):
                reasons.append(f'{name}: final status differs from final epoch record')
        except (ValueError, KeyError) as error:
            reasons.append(f'{name}: {error}')
    if counts[0] != counts[1]:
        reasons.append('unequal effective optimizer update budgets')
    result = dict(comparable=not reasons, reasons=reasons,
                  optimizer_updates=dict(zip(GROUPS, counts)))
    if reasons:
        return result
    last = {name: statuses[name]['metrics'] for name in GROUPS}
    initial_gap = delta(initials[GROUPS[1]], initials[GROUPS[0]])
    final_gap = delta(last[GROUPS[1]], last[GROUPS[0]])
    changes = [a-b for a, b in zip(final_gap['all_12'], initial_gap['all_12'])]
    best = {name: max(records[name], key=lambda r: r['metrics']['coco_eval_bbox'][0])
            for name in GROUPS}
    result.update(initial_metrics=initials, last_metrics=last, metric_source='EMA',
        last_vs_own_initial={name: delta(last[name], initials[name]) for name in GROUPS},
        initial_content_vs_frontend=initial_gap, last_content_vs_frontend=final_gap,
        change_in_content_advantage=dict(zip(('AP', 'AP50', 'AP75', 'APs', 'APm', 'APl'),
                                             changes[:6]), all_12=changes),
        best_ema={name: dict(epoch=best[name]['epoch'], metrics=best[name]['metrics'])
                  for name in GROUPS}, delta_units='percentage points',
        interpretation='Both trained seed2 frontends continue from their own fifth-epoch EMA '
        'with identical G5 initial state and four added epochs. Initial scores differ by design. '
        'The final method gap and its change are not proof that unfreezing beats frozen continuation.')
    return result


def prepare(output):
    import torch
    checkpoints, expected, reference = {}, {}, None
    for name in GROUPS:
        path = PARENT / 'results' / name / 'last.pth'
        checkpoint = torch.load(path, map_location='cpu')
        if checkpoint.get('epoch') != 4 or checkpoint.get('frozen_g5_unchanged') is not True:
            raise ValueError(f'{name}: expected the completed frozen-G5 fifth epoch')
        state = checkpoint['ema']['module']
        has_content = any(k.startswith('frontend.content_head.') for k in state)
        if has_content != (name == 'c_frontend_content'):
            raise ValueError(f'{name}: content head mismatch')
        current = {k: v for k, v in state.items() if not k.startswith('frontend.')}
        if reference is None:
            reference = current
        elif (set(reference) != set(current) or
              any(not torch.equal(reference[k], current[k]) for k in reference)):
            raise ValueError('The two source checkpoints do not share identical G5 state')
        metric_vector(checkpoint['metrics'])
        expected[name] = checkpoint['metrics']
        checkpoints[name] = str(path)
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    shutil.copytree(PARENT / 'source', source, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in GROUPS:
        path = source / f'configs/{name}.yml'
        config = yaml.safe_load(path.read_text())
        config.update(epochs=4, seed=2, controlled_seed=2, resume=None, tuning=None,
                      output_dir=str(output / 'results' / name))
        path.write_text(yaml.safe_dump(config, sort_keys=False))
    for name in OVERLAY:
        destination = source / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    manifest = dict(source_parent=str(PARENT / 'source'), source=str(source),
        checkpoints=checkpoints, checkpoint_weights='ema.module', source_training_job=22368,
        expected_initial_metrics=expected, common_g5_initial_equal=True,
        common_g5_tensors=len(reference), seed=2, model_init_seed=2, data_seed=2,
        groups_in_order=list(GROUPS), mode='joint_tune', epochs_per_group=4,
        expected_updates_per_group=1616, total_batch_size=16, validation_total_batch_size=32,
        initialization='Full trained fifth-epoch EMA per group; fresh optimizer/scaler/full-model EMA',
        training_scope='Native config trainable parameters; keep HGNet stem/FrozenBN restrictions',
        content_alpha=1., scale_conditioning=False, decoder_queries=300, encoder_pool=1200,
        g5_layers=6, ddf=0, max_simultaneous_gpus=8, pinned_nodes=[],
        optimizer=dict(name='AdamW', backbone_lr=1e-5, g5_lr=2.5e-5, frontend_lr=1e-3,
                       weight_decay=1.25e-4, norm_weight_decay=0., clip_max_norm=.1),
        ema=dict(scope='full_model', decay=.999, warmups=0),
        preflight=dict(mode='joint_capacity', groups=list(GROUPS), gpus=8,
                       image_size=800, total_batch_size=16, updates=2),
        primary_comparison='Final fourth added epoch B-A and change from initial B-A', overlay=list(OVERLAY))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(output=str(output), common_g5_initial_equal=True,
                         source_initial_ap={k: v['coco_eval_bbox'][0]*100 for k, v in expected.items()})))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare').add_argument('--output-dir', required=True, type=Path)
    sub.add_parser('compare').add_argument('--experiment-root', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output_dir.resolve())
    else:
        root = args.experiment_root
        manifest = json.loads((root / 'manifest.json').read_text())
        initials, statuses, records = {}, {}, {}
        for name in GROUPS:
            directory = root / 'results' / name
            initials[name] = json.loads((directory / 'initial_metrics.json').read_text())
            statuses[name] = json.loads((directory / 'status.json').read_text())
            records[name] = [json.loads(s) for s in (directory / 'metrics.jsonl').read_text().splitlines()]
        result = compare_runs(manifest, initials, statuses, records)
        (root / 'joint_tune_comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        print(json.dumps(result, allow_nan=False), flush=True)
        sys.exit(0 if result['comparable'] else 4)


if __name__ == '__main__':
    main()
