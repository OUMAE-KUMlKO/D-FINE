#!/usr/bin/env python3
"""Probe or evaluate G5 edge buckets, or time them against query buckets."""

import argparse
from contextlib import contextmanager
import itertools
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import evaluate_g5_wide_band as wide
from tools import g5_wide_band
from tools.evaluate_g5_wide_adaptation import paired_model_spec
from tools.g5_wide_band_edge_buckets import (
    EDGE_CHUNK_SIZE, QUERY_CHUNK_SIZE, STEP_PX, EdgeBucketWideBandEvidence,
)


@contextmanager
def experiment_context(entry, model, spec, step_px, wide_chunk_size, collect_stats=True):
    if (step_px, wide_chunk_size) != (STEP_PX, QUERY_CHUNK_SIZE):
        raise ValueError('Edge buckets require the 2 px band and 128-query reference')
    original_encode = g5_wide_band.encode_wide_band
    with EdgeBucketWideBandEvidence(model, collect_stats=collect_stats) as evidence, \
            entry.cache_context(model, spec) as cache, wide.fastpath_context(model, 'both') as fastpath:
        yield evidence, cache, fastpath
    if g5_wide_band.encode_wide_band is not original_encode:
        raise RuntimeError('Wide-band encoder was not restored')


@contextmanager
def use_edge_context():
    original = wide.experiment_context
    wide.experiment_context = experiment_context
    try:
        yield
    finally:
        wide.experiment_context = original


def compare_snapshots(reference, candidate):
    return {name: wide.tensor_difference(value, candidate[name], feature=name == 'pre_gate_evidence',
                atol=1e-4 if name == 'pred_logits' else 1e-5)
            for name, value in reference.items()}


def validates_edge_work(reference, candidate):
    before, after = reference['wide_band'], candidate['wide_band']
    query_counts = ('total_queries', 'encoded_queries', 'fallback_queries', 'bucket_queries',
                    'encoded_points', 'fallback_points')
    return (all(before[name] == after[name] for name in query_counts)
            and sum(after['bucket_edges'].values()) == 4 * after['encoded_queries']
            and after['padded_points'] <= before['padded_points'])


def encoding_work(execution):
    band, layer = execution['wide_band'], execution['cache']['layers'][0]
    counters = ('grid_sample_calls', 'strip_encoder_calls', 'edge_fusion_calls')
    return dict(padded_points=band['padded_points'], **{name: layer[name] for name in counters})


def run_probe(entry, model, spec):
    _, loader = wide.validation_loader(spec, batch_size=1, workers=0)
    before_state, before_methods = wide.state_stamp(model), wide.restoration_stamp(model)
    comparisons = []
    with torch.inference_mode(), torch.autocast('cuda', enabled=False):
        for images, targets in itertools.islice(loader, 4):
            if images.shape != (1, 3, 640, 640):
                raise ValueError('Expected native batch1 640x640 validation images')
            args = (entry, model, spec, images.cuda(), STEP_PX, QUERY_CHUNK_SIZE)
            reference, reference_execution = wide.probe_forward(*args)
            with use_edge_context():
                candidate, candidate_execution = wide.probe_forward(*args)
            restored, _ = wide.probe_forward(*args)
            differences = compare_snapshots(reference, candidate)
            restoration = compare_snapshots(reference, restored)
            state_unchanged = wide.state_stamp(model) == before_state
            methods_restored = wide.restoration_stamp(model) == before_methods
            counts_valid = validates_edge_work(reference_execution, candidate_execution)
            passed = (all(row['close'] for row in differences.values()) and counts_valid
                      and state_unchanged and methods_restored
                      and all(row['close'] for row in restoration.values()))
            work = dict(wide_2px=encoding_work(reference_execution),
                        edge_2px=encoding_work(candidate_execution))
            image_id = int(targets[0]['image_id'].item())
            comparisons.append(dict(image_id=image_id, passed=passed, differences=differences,
                restored_predictions=restoration, methods_restored=methods_restored,
                state_unchanged=state_unchanged, counts_valid=counts_valid, work=work,
                wide_2px_execution=reference_execution, edge_2px_execution=candidate_execution))
            print(json.dumps(dict(image_id=image_id, passed=passed, **work)), flush=True)
    return dict(images=comparisons, passed=len(comparisons) == 4 and all(x['passed'] for x in comparisons),
                comparison='The same first four native validation images and weights')


def run_evaluation(entry, model, postprocessor, loaded, spec):
    with use_edge_context():
        report = wide.run_evaluation(entry, model, postprocessor, loaded, spec, STEP_PX, QUERY_CHUNK_SIZE)
    del report['delta_points'], report['expected_metrics']
    report['interpretation'] = 'Single-GPU native COCO metrics for the selected weights and edge buckets'
    return report


def run_benchmark(entry, model, postprocessor, spec):
    generator = torch.Generator(device='cuda:0').manual_seed(0)
    images = torch.rand(1, 3, 640, 640, device='cuda:0', generator=generator)
    sizes = torch.tensor([[640, 640]], device='cuda:0', dtype=torch.long)
    before_state, before_methods = wide.state_stamp(model), wide.restoration_stamp(model)
    forwards = 1 + wide.WARMUP + wide.ITERATIONS * wide.REPEATS
    cases = {}
    benchmark_cases = (('wide_begin', wide.experiment_context), ('edge_2px', experiment_context),
                       ('wide_end', wide.experiment_context))
    for name, context in benchmark_cases:
        print(f'Timing {name}', flush=True)
        with context(entry, model, spec, STEP_PX, QUERY_CHUNK_SIZE, collect_stats=False) as contexts:
            timing = entry.time_precision(model, postprocessor, images, sizes, 'fp32',
                                          wide.WARMUP, wide.ITERATIONS, wide.REPEATS)
        execution = wide.execution_report(entry, contexts, forwards, forwards, QUERY_CHUNK_SIZE)
        state_unchanged = wide.state_stamp(model) == before_state
        methods_restored = wide.restoration_stamp(model) == before_methods
        cases[name] = dict(**timing, execution=execution, state_unchanged=state_unchanged,
            methods_restored=methods_restored,
            passed=timing['finite_outputs'] and state_unchanged and methods_restored)
    baseline_names = ('wide_begin', 'wide_end')
    candidate = cases['edge_2px']
    counts_valid = all(validates_edge_work(cases[name]['execution'], candidate['execution'])
                       for name in baseline_names)
    reference_name = min(baseline_names, key=lambda name: cases[name]['forward_and_postprocess']['mean_ms'])
    reference_ms = cases[reference_name]['forward_and_postprocess']['mean_ms']
    candidate_ms = candidate['forward_and_postprocess']['mean_ms']
    return dict(passed=all(case['passed'] for case in cases.values()) and counts_valid,
        cases=cases, counts_valid=counts_valid, reference_wide_case=reference_name,
        latency_improvement_pct=100 * (reference_ms - candidate_ms) / reference_ms,
        timing_input='GPU-resident uniform random [1,3,640,640], seed 0', postprocess='native GPU',
        warmup=wide.WARMUP, iterations_per_round=wide.ITERATIONS, repeats=wide.REPEATS)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--checkpoint', help='Optional raw checkpoint from the paired adaptation')
    parser.add_argument('--phase', required=True, choices=('probe', 'evaluate', 'benchmark'))
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError('Refusing to replace an existing result')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('Edge bucket evaluation requires one GPU process')
    spec = wide.archive.read_spec(args.model_spec)
    if Path(spec['source']) != ROOT:
        raise ValueError('Execute the runner from the selected frozen source')
    trained = args.checkpoint is not None
    if trained:
        checkpoint_path = Path(args.checkpoint).resolve()
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        spec = paired_model_spec(spec, checkpoint_path, checkpoint)
        del checkpoint

    entry = wide.stage1.benchmark_entry()
    model, postprocessor, loaded = wide.stage1.prepare(entry, spec)
    model.float().requires_grad_(False)
    if args.phase == 'probe':
        report = run_probe(entry, model, spec)
    elif args.phase == 'evaluate':
        report = run_evaluation(entry, model, postprocessor, loaded, spec)
    else:
        report = run_benchmark(entry, model, postprocessor, spec)
    report.update(phase=args.phase, step_px=STEP_PX, wide_chunk_size=QUERY_CHUNK_SIZE,
        edge_chunk_size=EDGE_CHUNK_SIZE, fallback_chunk_size=wide.BASELINE_CHUNK_SIZE,
        precision='fp32', world_size=1, requires_grad=False, trained=trained,
        calibration_steps=0, weight_source='paired_adapted_raw' if trained else 'archive_ema',
        model_spec={key: value for key, value in spec.items() if key != 'expected_metrics'},
        loaded=loaded, environment=wide.stage1.environment())
    report['passed'] = report['passed'] and loaded['strict_load']
    wide.archive.write_json(output, report)
    print(json.dumps(dict(phase=args.phase, passed=report['passed'], output=str(output),
        metric_points=report.get('metric_points'), reference_wide_case=report.get('reference_wide_case'),
        latency_improvement_pct=report.get('latency_improvement_pct'))), flush=True)
    if not report['passed']:
        raise RuntimeError('Wide edge bucket validation failed; see the saved result')


if __name__ == '__main__':
    main()
