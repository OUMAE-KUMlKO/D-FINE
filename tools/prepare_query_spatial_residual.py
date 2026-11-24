#!/usr/bin/env python3
"""Prepare a fixed-budget continuation control versus independent spatial output."""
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

PARENT = ROOT / 'output/g5_query_content_spatial_20261123_r1'
CHECKPOINT = PARENT / 'results/spatial_adapter/last.pth'
GROUPS = ('control', 'residual')
RESIDUAL_KEY = 'frontend.content_head.spatial_residual_projection.weight'
OVERLAY = ('src/zoo/dfine/boundary_score.py', 'tools/train_query_content.py',
    'tools/prepare_query_spatial_residual.py', 'tools/preflight_query_spatial_residual.py',
    'slurm_files/run_query_spatial_residual.slurm', 'tests/test_query_spatial_residual.py',
    'tests/test_query_spatial_residual_experiment.py', 'tests/test_query_spatial_residual_preflight.py',
    'tests/test_query_content_spatial_training.py',
    'docs/query_improve_research/content_spatial_residual_plan_20261123.md')


def build_group_configs(base, output):
    configs = {}
    for group in GROUPS:
        config = deepcopy(base)
        config.update(epochs=3, seed=0, controlled_seed=0, resume=None, tuning=None,
                      output_dir=str(output / 'results' / group))
        model = config['DFINEBoundaryScore']
        if not (model.get('use_query_content') and model.get('content_query_conditioned')
                and model.get('detach_content_evidence') is False
                and model.get('query_conditioned', False) is False
                and model.get('content_spatial_mode') == 'centered'):
            raise ValueError('Expected the trained centered spatial content model')
        if config['train_dataloader']['total_batch_size'] != 16:
            raise ValueError('Expected total training batch size 16')
        model['content_spatial_residual'] = group == 'residual'
        configs[group] = config
    return configs


def build_initial_checkpoint(checkpoint, source_checkpoint):
    import torch
    if checkpoint.get('epoch') != 2:
        raise ValueError('Expected the third-epoch spatial EMA')
    state = checkpoint.get('ema', {}).get('module')
    if not isinstance(state, dict) or RESIDUAL_KEY in state:
        raise ValueError('Expected the original spatial EMA without the new residual')
    spatial = state.get('frontend.content_head.spatial_projection.weight')
    output = state.get('frontend.content_head.output_projection.weight')
    if (not isinstance(spatial, torch.Tensor) or tuple(spatial.shape) != (32, 1152)
            or not bool(spatial.count_nonzero()) or not isinstance(output, torch.Tensor)
            or tuple(output.shape) != (256, 32)):
        raise ValueError('Expected trained nonzero Ws and the original 32-to-256 output')
    metric_vector(checkpoint['metrics'])
    expanded = dict(state)
    expanded[RESIDUAL_KEY] = torch.zeros_like(output)
    return dict(epoch=2, ema=dict(module=expanded), metrics=deepcopy(checkpoint['metrics']),
                source_checkpoint=str(source_checkpoint), initialized_new_keys=[RESIDUAL_KEY],
                initialization='Full trained spatial EMA plus one zero output projection; no optimizer resume')


def compare_runs(manifest, initials, statuses, records, traces):
    reasons = []
    if not (manifest.get('seed') == 0 and manifest.get('epochs') == 3
            and manifest.get('primary_epoch') == 3 and manifest.get('expected_updates_per_group') == 1212
            and manifest.get('shared_initial_tensors_equal') is True
            and manifest.get('new_projection_zero') is True):
        reasons.append('Invalid initial state or fixed budget')
    try:
        for group in GROUPS:
            status = statuses[group]
            expected = dict(status='completed', mode='g5_pair', g5_update='trainable',
                content_supervision='all', completed_epochs=3, total_batch_size=16,
                optimizer_updates=1212, attempted_updates=1212, ema_updates=1212, skipped_updates=0,
                amp_init_scale=256, bn_policy='eval_both', gradient_scope='native_all_parameters',
                fixed_state_unchanged=True, g5_state_unchanged=False, multi_seed_repeat=True,
                training_seed=0, planned_epochs=3, content_spatial_mode='centered',
                content_spatial_residual=group == 'residual')
            bad = [key for key, value in expected.items() if status.get(key) != value]
            if bad or status.get('score_only_control', False):
                reasons.append(f'{group}: protocol/state mismatch {bad}')
            if not metrics_equal(initials[group], manifest['expected_initial_metrics']):
                reasons.append(f'{group}: initial metrics differ from the source EMA')
            rows = records[group]
            if [row.get('epoch') for row in rows] != [0, 1, 2]:
                reasons.append(f'{group}: missing fixed epochs')
            for epoch, row in enumerate(rows):
                metric_vector(row['metrics'])
                expected_epoch = dict(completed_epochs=epoch+1, actual_updates=404, skipped_updates=0,
                    total_actual_updates=404*(epoch+1), total_skipped_updates=0,
                    attempted_updates=404*(epoch+1), ema_updates=404*(epoch+1),
                    fixed_state_unchanged=True, g5_state_unchanged=False)
                if any(row.get(key) != value for key, value in expected_epoch.items()):
                    reasons.append(f'{group}: invalid epoch{epoch+1} budget/state')
            if not rows or not metrics_equal(status['metrics'], rows[-1]['metrics']):
                reasons.append(f'{group}: final metrics mismatch')
            ranks = traces[group]
            if len(ranks) != 8 or any(len(rows) != 1212 for rows in ranks):
                reasons.append(f'{group}: incomplete per-rank traces')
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
        if not metrics_equal(initials['control'], initials['residual']):
            reasons.append('Initial metrics differ between arms')
        inputs_equal = (len(traces['control']) == len(traces['residual']) == 8 and all(
            len(a) == len(b) == 1212 and all((x.get('image_ids'), x.get('input_hw')) ==
                (y.get('image_ids'), y.get('input_hw')) for x,y in zip(a,b))
            for a,b in zip(traces['control'], traces['residual'])))
        if not inputs_equal:
            reasons.append('Training image order or input sizes differ')
    except (KeyError, ValueError, TypeError) as error:
        reasons.append(f'Missing or invalid evidence: {error}')
    result = dict(comparable=not reasons, reasons=reasons, seed=0, primary_epoch=3,
                  delta_units='percentage points', metric_source='same_epoch_ema',
                  interpretation='Original spatial model continuation versus added zero-initialized independent spatial output; residual has 8192 extra parameters. Not a pure gate or capacity ablation; neither arm is independent C.')
    if not reasons:
        result.update(initial_metrics=initials, all_8ranks_1212steps_image_order_and_sizes_equal=True,
            epochs=[dict(completed_epochs=i+1, metrics={g:records[g][i]['metrics'] for g in GROUPS},
                residual_minus_control=delta(records['residual'][i]['metrics'], records['control'][i]['metrics']),
                own_initial_to_epoch={g:delta(records[g][i]['metrics'],initials[g]) for g in GROUPS}) for i in range(3)])
    return result


def prepare(output):
    import torch
    checkpoint = torch.load(CHECKPOINT, map_location='cpu')
    status = json.loads((CHECKPOINT.parent/'status.json').read_text())
    if (status.get('status') != 'completed' or status.get('completed_epochs') != 3
            or status.get('skipped_updates') != 0 or not metrics_equal(status['metrics'], checkpoint['metrics'])):
        raise ValueError('Source training status does not match the completed spatial EMA')
    initialized = build_initial_checkpoint(checkpoint, CHECKPOINT)
    source_parent = PARENT/'source'
    configs = build_group_configs(yaml.safe_load((source_parent/'configs/spatial_adapter.yml').read_text()), output)
    for relative in OVERLAY:
        if not (ROOT/relative).is_file():
            raise FileNotFoundError(ROOT/relative)
    output.mkdir(parents=True, exist_ok=False)
    source = output/'source'
    shutil.copytree(source_parent, source, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for relative in OVERLAY:
        destination = source/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative,destination)
    for group, config in configs.items():
        (source/f'configs/{group}.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    residual_checkpoint = output/'initial_with_spatial_residual.pth'
    torch.save(initialized,residual_checkpoint)
    manifest = dict(source_parent=str(source_parent),source=str(source),checkpoint=str(CHECKPOINT),
        residual_checkpoint=str(residual_checkpoint),checkpoint_weights='ema.module',source_epoch=2,
        source_training_job_id=22521,initialized_new_keys=[RESIDUAL_KEY],added_parameters=8192,
        shared_initial_tensors_equal=True,new_projection_zero=True,expected_initial_metrics=checkpoint['metrics'],
        groups_in_order=list(GROUPS),content_spatial_mode='centered',
        content_spatial_residual=dict(control=False,residual=True),seed=0,epochs=3,primary_epoch=3,
        updates_per_epoch=404,expected_updates_per_group=1212,total_batch_size=16,validation_total_batch_size=32,
        mode='g5_pair',multi_seed_repeat=True,g5_update='trainable',amp_init_scale=256,amp_growth_interval=2000,
        bn_policy='eval_both',gradient_scope='native_all_parameters',
        optimizer=dict(name='AdamW',backbone_lr=1e-5,g5_lr=2.5e-5,frontend_lr=1e-3,
                       weight_decay=1.25e-4,norm_weight_decay=0.,clip_max_norm=.1),
        ema=dict(scope='full_model',decay=.999,warmups=0),
        initialization=initialized['initialization'],new_losses=[],gate_floor=None,
        decoder_queries=300,encoder_pool=1200,g5_layers=6,ddf=0,max_simultaneous_gpus=8,pinned_nodes=[],
        preflight=dict(required=True,report='preflight.json',real_decoder_gradient=True,
                       capacity_updates=2,capacity_image_size=800,transient_state_discarded=True),
        overlay=list(OVERLAY),submission_status='prepared')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(output=str(output),initial_AP=checkpoint['metrics']['coco_eval_bbox'][0]*100)),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    sub.add_parser('prepare').add_argument('--output-dir',type=Path,required=True)
    sub.add_parser('compare').add_argument('--experiment-root',type=Path,required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output_dir.resolve())
        return
    root = args.experiment_root
    read = lambda path: json.loads(path.read_text())
    initials,statuses,records,traces = {},{},{},{}
    for group in GROUPS:
        directory = root/'results'/group
        initials[group] = read(directory/'initial_metrics.json')
        statuses[group] = read(directory/'status.json')
        records[group] = [json.loads(line) for line in (directory/'metrics.jsonl').read_text().splitlines()]
        traces[group] = [[json.loads(line) for line in (directory/f'pair_trace_rank{rank}.jsonl').read_text().splitlines()] for rank in range(8)]
    result = compare_runs(read(root/'manifest.json'),initials,statuses,records,traces)
    if read(root/'preflight.json').get('passed') is not True:
        result['reasons'].append('Real-model preflight failed')
    for group in GROUPS:
        capacity = read(root/'capacity'/group/'status.json')
        expected = dict(status='completed',mode='g5_pair_capacity',optimizer_updates=2,ema_updates=2,
            skipped_updates=0,diagnostics_passed=True,content_spatial_mode='centered',
            content_spatial_residual=group=='residual',amp_init_scale=256,
            fixed_state_unchanged=True,g5_state_unchanged=False)
        if any(capacity.get(key)!=value for key,value in expected.items()):
            result['reasons'].append(f'{group}: capacity/state preflight failed')
    result['comparable'] = not result['reasons']
    (root/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(comparable=result['comparable'],reasons=result['reasons'])),flush=True)
    sys.exit(0 if result['comparable'] else 4)


if __name__ == '__main__':
    main()
