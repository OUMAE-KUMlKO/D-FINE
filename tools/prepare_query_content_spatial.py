#!/usr/bin/env python3
"""Prepare and compare mean versus ordered spatial content from one trained EMA."""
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
from tools.prepare_g5_freeze_pair import delta, metrics_equal

TRAINING_ROOT = ROOT / 'output/g5_content_joint_three_seed_20ep_20261123'
SOURCE_PARENT = TRAINING_ROOT / 'source'
CHECKPOINT = TRAINING_ROOT / 'results/seed0/B/last.pth'
GROUPS = ('mean_adapter', 'spatial_adapter')
MODES = dict(zip(GROUPS, ('mean', 'centered')))
SPATIAL_KEY = 'frontend.content_head.spatial_projection.weight'
OVERLAY = ('src/zoo/dfine/boundary_score.py', 'tools/train_query_content.py',
           'tools/prepare_query_content_spatial.py', 'tools/preflight_query_content_spatial.py',
           'slurm_files/run_query_content_spatial.slurm', 'tests/test_query_content_spatial.py',
           'tests/test_query_content_spatial_training.py',
           'tests/test_query_content_spatial_experiment.py',
           'docs/query_improve_research/content_spatial_evidence_plan_20261123.md')


def build_group_configs(base, output):
    configs = {}
    for group, mode in MODES.items():
        config = deepcopy(base)
        config.update(epochs=3, seed=0, controlled_seed=0, resume=None, tuning=None,
                      output_dir=str(output / 'results' / group))
        model = config['DFINEBoundaryScore']
        if not (model.get('use_query_content') and model.get('content_query_conditioned')
                and model.get('detach_content_evidence') is False
                and model.get('query_conditioned', False) is False):
            raise ValueError('Expected the trained query-conditioned content model with shared evidence')
        if config['train_dataloader']['total_batch_size'] != 16:
            raise ValueError('Spatial comparison retains total training batch size 16')
        model['content_spatial_mode'] = mode
        configs[group] = config
    return configs


def build_initial_checkpoint(checkpoint, source_checkpoint, source_skipped_updates):
    import torch
    if checkpoint.get('epoch') != 19:
        raise ValueError('Expected the twentieth-epoch content EMA')
    state = checkpoint.get('ema', {}).get('module')
    if not isinstance(state, dict) or SPATIAL_KEY in state:
        raise ValueError('Expected the original complete EMA without the spatial projection')
    weight = state.get('frontend.content_head.input_projection.weight')
    if not isinstance(weight, torch.Tensor) or tuple(weight.shape) != (32, 384):
        raise ValueError('Expected the original 384-to-32 content projection')
    metric_vector(checkpoint['metrics'])
    expanded = dict(state)
    expanded[SPATIAL_KEY] = weight.new_zeros((32, 1152))
    return dict(epoch=19, ema=dict(module=expanded), metrics=deepcopy(checkpoint['metrics']),
                source_checkpoint=str(source_checkpoint),
                source_training_skipped_updates=source_skipped_updates,
                initialized_new_keys=[SPATIAL_KEY],
                initialization='Original twentieth-epoch EMA plus one zero-initialized projection; no optimizer resume')


def compare_runs(manifest, initials, statuses, records, traces):
    reasons = []
    if not (manifest.get('seed') == 0 and manifest.get('epochs') == 3
            and manifest.get('primary_epoch') == 3 and manifest.get('updates_per_epoch') == 404
            and manifest.get('expected_updates_per_group') == 1212
            and manifest.get('common_initial_state_equal') is True):
        reasons.append('Invalid common initialization, seed or fixed budget')
    try:
        for group, mode in MODES.items():
            status = statuses[group]
            expected = dict(status='completed', mode='g5_pair', g5_update='trainable',
                content_supervision='all', completed_epochs=3, total_batch_size=16,
                optimizer_updates=1212, attempted_updates=1212, ema_updates=1212, skipped_updates=0,
                amp_init_scale=256, bn_policy='eval_both', gradient_scope='native_all_parameters',
                fixed_state_unchanged=True, g5_state_unchanged=False, multi_seed_repeat=True,
                training_seed=0, planned_epochs=3, content_spatial_mode=mode)
            bad = [key for key, value in expected.items() if status.get(key) != value]
            if bad:
                reasons.append(f'{group}: protocol/state mismatch: {bad}')
            if status.get('score_only_control', False):
                reasons.append(f'{group}: content head was disabled')
            if not metrics_equal(initials[group], manifest['expected_initial_metrics']):
                reasons.append(f'{group}: initial twelve metrics differ from the common source')
            rows = records[group]
            if [row.get('epoch') for row in rows] != [0, 1, 2]:
                reasons.append(f'{group}: expected all three fixed epoch records')
            for epoch, row in enumerate(rows):
                metric_vector(row['metrics'])
                fields = dict(completed_epochs=epoch+1, actual_updates=404, skipped_updates=0,
                    total_actual_updates=404*(epoch+1), total_skipped_updates=0,
                    attempted_updates=404*(epoch+1), ema_updates=404*(epoch+1),
                    fixed_state_unchanged=True, g5_state_unchanged=False)
                if any(row.get(key) != value for key, value in fields.items()):
                    reasons.append(f'{group}: invalid epoch{epoch+1} budget/state')
            if not rows or not metrics_equal(status['metrics'], rows[-1]['metrics']):
                reasons.append(f'{group}: final metrics differ from the epoch record')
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
                    valid = valid and all(isinstance(row.get(key), (int, float)) and math.isfinite(row[key])
                                          for key in ('loss', 'grad_norm'))
                    if not valid:
                        reasons.append(f'{group}: invalid trace rank{rank}/attempt{index+1}')
                        break
        if not metrics_equal(initials[GROUPS[0]], initials[GROUPS[1]]):
            reasons.append('Different initial twelve metrics across groups')
        equal = len(traces[GROUPS[0]]) == len(traces[GROUPS[1]]) == 8 and all(
            len(a) == len(b) == 1212 and all(
                (x.get('image_ids'), x.get('input_hw')) == (y.get('image_ids'), y.get('input_hw'))
                for x, y in zip(a, b)) for a, b in zip(traces[GROUPS[0]], traces[GROUPS[1]]))
        if not equal:
            reasons.append('Different per-rank image order or input sizes')
    except (KeyError, ValueError, TypeError) as error:
        reasons.append(f'Missing or invalid evidence: {error}')
    result = dict(seed=0, comparable=not reasons, reasons=reasons, primary_epoch=3,
                  delta_units='percentage points', metric_source='same_epoch_ema',
                  interpretation='Same trained content EMA and added projection parameters; only its input representation differs. Single seed, three epochs; neither group is an independent C control.')
    if reasons:
        return result
    epochs = []
    for epoch in range(3):
        metrics = {group: records[group][epoch]['metrics'] for group in GROUPS}
        epochs.append(dict(completed_epochs=epoch+1, metrics=metrics,
            spatial_minus_mean=delta(metrics[GROUPS[1]], metrics[GROUPS[0]]),
            own_initial_to_epoch={group: delta(metrics[group], initials[group]) for group in GROUPS}))
    result.update(initial_metrics=initials,
        initial_spatial_minus_mean=delta(initials[GROUPS[1]], initials[GROUPS[0]]), epochs=epochs,
        all_8ranks_1212steps_image_order_and_sizes_equal=True)
    return result


def prepare(output):
    import torch
    checkpoint = torch.load(CHECKPOINT, map_location='cpu')
    status = json.loads((CHECKPOINT.parent / 'status.json').read_text())
    if status.get('completed_epochs') != 20 or not metrics_equal(status['metrics'], checkpoint['metrics']):
        raise ValueError('Source training status does not match the twentieth-epoch checkpoint')
    initialized = build_initial_checkpoint(checkpoint, CHECKPOINT, status['skipped_updates'])
    original_config = SOURCE_PARENT / 'configs/seed0_B.yml'
    configs = build_group_configs(yaml.safe_load(original_config.read_text()), output)
    for relative in OVERLAY:
        if not (ROOT / relative).is_file():
            raise FileNotFoundError(ROOT / relative)
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    shutil.copytree(SOURCE_PARENT, source, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for relative in OVERLAY:
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    for group, config in configs.items():
        (source / f'configs/{group}.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    common = output / 'initial_with_spatial_projection.pth'
    torch.save(initialized, common)
    manifest = dict(source_parent=str(SOURCE_PARENT), source=str(source),
        original_checkpoint=str(CHECKPOINT), original_config=str(original_config),
        checkpoint=str(common), checkpoint_weights='ema.module', source_epoch=19,
        source_training_job_id=22456, source_training_skipped_updates=status['skipped_updates'],
        source_training_protocol_passed=False, initialized_new_keys=[SPATIAL_KEY],
        added_parameters=36864, common_initial_state_equal=True,
        expected_initial_metrics=checkpoint['metrics'], groups_in_order=list(GROUPS),
        content_spatial_mode=MODES, seed=0, epochs=3, primary_epoch=3,
        updates_per_epoch=404, expected_updates_per_group=1212,
        total_batch_size=16, validation_total_batch_size=32, mode='g5_pair',
        multi_seed_repeat=True, g5_update='trainable', amp_init_scale=256,
        amp_growth_interval=2000, bn_policy='eval_both', gradient_scope='native_all_parameters',
        optimizer=dict(name='AdamW', backbone_lr=1e-5, g5_lr=2.5e-5, frontend_lr=1e-3,
                       content_head_lr=1e-3, weight_decay=1.25e-4, norm_weight_decay=0., clip_max_norm=.1),
        ema=dict(scope='full_model', decay=.999, warmups=0, fixed_state='exact copy'),
        initialization=initialized['initialization'], content_alpha=1., scale_conditioning=False,
        decoder_queries=300, encoder_pool=1200, g5_layers=6, ddf=0,
        max_simultaneous_gpus=8, pinned_nodes=[],
        preflight=dict(required=True, report='preflight.json', real_decoder_gradient=True,
                       capacity_updates=2, capacity_image_size=800, transient_state_discarded=True),
        overlay=list(OVERLAY), submission_status='prepared')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(output=str(output), checkpoint=str(common), groups=list(GROUPS),
                         initial_AP=checkpoint['metrics']['coco_eval_bbox'][0]*100)), flush=True)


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
    initials, statuses, records, traces = {}, {}, {}, {}
    for group in GROUPS:
        directory = root / 'results' / group
        initials[group] = read(directory / 'initial_metrics.json')
        statuses[group] = read(directory / 'status.json')
        records[group] = [json.loads(line) for line in (directory / 'metrics.jsonl').read_text().splitlines()]
        traces[group] = [[json.loads(line) for line in (directory / f'pair_trace_rank{rank}.jsonl').read_text().splitlines()]
                         for rank in range(8)]
    result = compare_runs(read(root / 'manifest.json'), initials, statuses, records, traces)
    if read(root / 'preflight.json').get('passed') is not True:
        result['reasons'].append('Real-model initialization and gradient preflight failed')
    for group in GROUPS:
        capacity = read(root / 'capacity' / group / 'status.json')
        expected = dict(status='completed', mode='g5_pair_capacity', optimizer_updates=2,
                        ema_updates=2, skipped_updates=0, diagnostics_passed=True,
                        content_spatial_mode=MODES[group], amp_init_scale=256,
                        fixed_state_unchanged=True, g5_state_unchanged=False)
        if any(capacity.get(key) != value for key, value in expected.items()):
            result['reasons'].append(f'{group}: capacity/state preflight failed')
    result['comparable'] = not result['reasons']
    path = root / 'comparison.json'
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(report=str(path), comparable=result['comparable'], reasons=result['reasons'])), flush=True)
    sys.exit(0 if result['comparable'] else 4)


if __name__ == '__main__':
    main()
