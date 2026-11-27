#!/usr/bin/env python3
"""Freeze, gate and summarize the single-group ten-epoch feature-V screen."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_query_content_ablation import metric_vector
from tools.prepare_query_attention import CHECKPOINT, CONFIG, checkpoint_info
from tools.prepare_query_attention_training import make_attention_checkpoint

PLAN = 'docs/query_improve_research/query_attention_feature_value_plan_20261124.md'
SLURM = 'slurm_files/run_query_attention_feature_value.slurm'
HISTORY = ROOT / 'output/g5_query_attention_24ep_20261124_r1/results/attention'
FEATURE_EXPERIMENT = ROOT / 'output/g5_query_attention_feature_value_20261124'
FIXED_PLAN = 'docs/query_improve_research/query_attention_onoff_and_improvement_20261125.md'


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def build_config(base, output, fixed_mass=None):
    config = deepcopy(base)
    if (config['DFINETransformer']['num_queries'] != 300
            or config['DFINETransformer']['num_layers'] != 6
            or config['DFINECriterion']['weight_dict']['loss_ddf'] != 0
            or config['DFINEBoundaryScore']['query_pool_size'] != 1200):
        raise ValueError('Expected the original six-layer, 300-query C/G5 without DDF')
    config['DFINEBoundaryScore'].update(
        use_query_content=True, content_attention=True, content_attention_value_source='feature',
        content_query_conditioned=False, content_spatial_mode='none', content_spatial_residual=False,
        query_conditioned=False, detach_content_evidence=False, selection_penalty=0.)
    if fixed_mass is not None:
        if fixed_mass != .01:
            raise ValueError('The approved fixed-mass screen uses exactly 0.01')
        config['DFINEBoundaryScore']['content_attention_fixed_mass'] = fixed_mass
    config['HGNetv2']['pretrained'] = False
    config['train_dataloader']['total_batch_size'] = 16
    config['val_dataloader']['total_batch_size'] = 32
    config.update(epochs=10, seed=0, controlled_seed=0, resume=None, tuning=None,
                  output_dir=str(output / 'results/attention'))
    return config


def validate_probe_reports(preflight, evaluation, expected_fixed_mass=None):
    if not (preflight.get('passed') is True and preflight.get('attention_value_source') == 'feature'
            and evaluation.get('attention_value_source') == 'feature'
            and all(evaluation.get(key) is True for key in (
                'passed', 'compatible', 'original_c_matches_checkpoint', 'all_selected_indices_equal',
                'all_reference_boxes_equal', 'all_candidate_logits_equal'))):
        raise ValueError('Feature-V gradient, initialization and selection checks must all pass')
    if any(x.get('attention_fixed_mass') != expected_fixed_mass for x in (preflight, evaluation)):
        raise ValueError('Probe reports have the wrong attention fixed mass')


def validate_fixed_initialization(checkpoint, reference):
    import torch

    if (reference.get('checkpoint_role') != 'untrained_attention_initialization'
            or reference.get('new_head_optimization_steps') != 0
            or reference.get('attention_value_source') != 'feature'):
        raise ValueError('The reference must be the fresh untrained V256 initialization')
    previous, current = reference['ema']['module'], checkpoint['ema']['module']
    if set(previous) != set(current) or any(not torch.equal(v, current[k]) for k, v in previous.items()):
        raise ValueError('Fixed-mass initialization must keep every original V256 state tensor identical')
    if max(abs(a-b) for a, b in zip(metric_vector(checkpoint['metrics']), metric_vector(reference['metrics']))) > 1e-5:
        raise ValueError('Fixed-mass initial metrics differ from the original V256 initialization')


def prepare(output, fixed_mass=None):
    import torch

    info = checkpoint_info(torch.load(CHECKPOINT, map_location='cpu', weights_only=False))
    config = build_config(yaml.safe_load(CONFIG.read_text()), output, fixed_mass=fixed_mass)
    historical_results = HISTORY if fixed_mass is None else FEATURE_EXPERIMENT / 'results/attention'
    plan = PLAN if fixed_mass is None else FIXED_PLAN
    history = [json.loads(line) for line in (historical_results / 'metrics.jsonl').read_text().splitlines()]
    reference = next(row for row in history if row['completed_epochs'] == 10)
    for relative in (plan, SLURM):
        if not (ROOT / relative).is_file():
            raise FileNotFoundError(relative)
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    source.mkdir()
    for name in ('src', 'tools'):
        shutil.copytree(ROOT / name, source / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (source / 'configs').mkdir()
    config_path = source / 'configs/attention.yml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    shutil.copy2(ROOT / plan, output / Path(plan).name)
    shutil.copy2(ROOT / SLURM, output / 'run_training.slurm')
    manifest = dict(checkpoint=str(CHECKPOINT), checkpoint_component='ema.module', config=str(config_path),
        source=str(source), source_training_job_id=21385, source_config=str(CONFIG), **info,
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        includes_uncommitted_changes=True, attention_value_source='feature', initialization_seed=0,
        attention_fixed_mass=fixed_mass, final_diagnostics=fixed_mass is not None,
        initial_boundary_attention_mass=.01, validation_total_batch_size=32, validation_images=548,
        seed=0, epochs=10, primary_epoch=10, updates_per_epoch=404, expected_optimizer_updates=4040,
        total_batch_size=16, amp_init_scale=256, amp_growth_interval=4041,
        g5_update='trainable', bn_policy='eval_both', max_gpus=8, pinned_nodes=[],
        original_c_control=False, optimizer_resume=False,
        historical_qkv=dict(results=str(historical_results), epoch=10, metrics=reference['metrics'],
                            optimizer_updates=reference['total_actual_updates'],
                            label='V32 joint softmax' if fixed_mass is None else 'V256 joint softmax'),
        mode='feature_value_attention_10_epoch_screen' if fixed_mass is None else 'fixed_mass_feature_attention_10_epoch_screen', status='prepared',
        thresholds=dict(max_ap_drop_pp=.10, max_relative_l2_p95=.05, min_cosine_p05=.995),
        interpretation='Single-seed direction screen; historical QKV reference, no new C control')
    if fixed_mass is not None:
        manifest['matching_initialization_reference'] = str(FEATURE_EXPERIMENT / 'initial_attention.pth')
    write_json(output / 'manifest.json', manifest)
    print(json.dumps(dict(output=str(output), mode=manifest['mode'])), flush=True)


def materialize(output):
    import torch
    from tools.probe_query_attention import build_model

    manifest = read_json(output / 'manifest.json')
    preflight, evaluation = [read_json(output / f'{name}.json') for name in ('preflight', 'evaluation')]
    validate_probe_reports(preflight, evaluation, expected_fixed_mass=manifest.get('attention_fixed_mass'))
    _, model, loaded = build_model(manifest)
    if model.frontend.content_head.value_projection.in_features != 256:
        raise ValueError('Expected an uncompressed 256-dimensional V input')
    original = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    checkpoint = make_attention_checkpoint(original, model.state_dict(), evaluation['reconstructed_metrics'],
                                           loaded['initialized_new_keys'])
    checkpoint.update(initialization='Archived C EMA plus fresh feature-V head; own measured initial metrics',
                      attention_value_source='feature', attention_fixed_mass=manifest.get('attention_fixed_mass'),
                      initialization_report=str(output / 'evaluation.json'))
    if manifest.get('attention_fixed_mass') is not None:
        reference = torch.load(manifest['matching_initialization_reference'], map_location='cpu', weights_only=False)
        validate_fixed_initialization(checkpoint, reference)
        manifest['all_V256_initial_tensors_equal'] = True
        manifest['V256_initial_metrics_match'] = True
    path = output / 'initial_attention.pth'
    if path.exists():
        raise FileExistsError(path)
    torch.save(checkpoint, path)
    manifest.update(status='initialization_passed', training_checkpoint=str(path),
                    expected_training_initial_metrics=evaluation['reconstructed_metrics'],
                    shared_C_tensors_equal=True, new_head_optimization_steps=0,
                    initialized_new_keys=loaded['initialized_new_keys'],
                    parameters=sum(p.numel() for p in model.parameters()),
                    head_parameters=sum(p.numel() for p in model.frontend.content_head.parameters()))
    write_json(output / 'manifest.json', manifest)
    print(json.dumps(dict(training_checkpoint=str(path), parameters=manifest['parameters'],
                         initial_AP=metric_vector(evaluation['reconstructed_metrics'])[0]*100)), flush=True)


def result_summary(status, rows, initial, previous, original_c, fixed_mass=None):
    expected = dict(status='completed', completed_epochs=10, optimizer_updates=4040, ema_updates=4040,
                    attempted_updates=4040, skipped_updates=0, content_attention=True,
                    content_attention_value_source='feature')
    if fixed_mass is not None:
        expected['content_attention_fixed_mass'] = fixed_mass
    issues = {key: status.get(key) for key, value in expected.items() if status.get(key) != value}
    if [row['completed_epochs'] for row in rows] != list(range(1, 11)):
        issues['completed_epoch_sequence'] = [row['completed_epochs'] for row in rows]
    def report(row):
        values = metric_vector(row['metrics'])
        return dict(epoch=row['completed_epochs'], metrics_pp=[v*100 for v in values], **{
            name: [(a-b)*100 for a, b in zip(values, metric_vector(base))]
            for name, base in [('minus_own_initial_pp', initial), ('minus_original_C_pp', original_c),
                               ('minus_old_qkv_epoch10_pp', previous)]})
    return dict(protocol_passed=not issues, protocol_issues=issues,
                primary=report(next(row for row in rows if row['completed_epochs'] == 10)),
                best=report(max(rows, key=lambda row: metric_vector(row['metrics'])[0])),
                metric_order=['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl', 'AR1', 'AR10', 'AR100',
                              'ARs', 'ARm', 'ARl'],
                interpretation='Best is secondary; only primary is the same-epoch historical comparison')


def summarize(output):
    manifest = read_json(output / 'manifest.json')
    result = output / 'results/attention'
    rows = [json.loads(line) for line in (result / 'metrics.jsonl').read_text().splitlines()]
    summary = result_summary(read_json(result / 'status.json'), rows,
                             manifest['expected_training_initial_metrics'],
                             manifest['historical_qkv']['metrics'], manifest['expected_metrics'],
                             fixed_mass=manifest.get('attention_fixed_mass'))
    summary.update(attention_fixed_mass=manifest.get('attention_fixed_mass'),
                   historical_reference=manifest['historical_qkv'])
    trace_matches = []
    for rank in range(8):
        name = f'pair_trace_rank{rank}.jsonl'
        def sequence(path):
            with path.open() as stream:
                rows = [json.loads(line) for line in stream]
            return [(r['epoch'], r['step'], r['image_ids'], r['input_hw']) for r in rows[:4040]]
        current, previous = sequence(result / name), sequence(Path(manifest['historical_qkv']['results']) / name)
        trace_matches.append(len(current) == len(previous) == 4040 and current == previous)
    summary.update(historical_input_order_and_scales_match=all(trace_matches), per_rank_trace_match=trace_matches,
                   historical_same_budget_comparable=summary['protocol_passed'] and all(trace_matches))
    write_json(output / 'summary.json', summary)
    manifest.update(status='completed', result_summary=str(output / 'summary.json'))
    write_json(output / 'manifest.json', manifest)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'output/g5_query_attention_feature_value_20261124')
    parser.add_argument('--stage', choices=('prepare', 'materialize', 'summarize'), default='prepare')
    parser.add_argument('--fixed-boundary-mass', type=float, choices=(.01,), default=None)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.output_dir.resolve(), fixed_mass=args.fixed_boundary_mass)
    else:
        globals()[args.stage](args.output_dir.resolve())
