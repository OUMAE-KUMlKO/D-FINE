#!/usr/bin/env python3
"""Evaluate G5 tap spacing or time both 2 px wide-band variants on one GPU."""

import argparse
from contextlib import contextmanager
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
from tools.g5_wide_band_spacing import NORMAL_SPACING_PX, WideBandSpacingEvidence


STEP_PX, CHUNK_SIZE = 2., 128


@contextmanager
def experiment_context(entry, model, spec, step_px, wide_chunk_size, collect_stats=True):
    if (step_px, wide_chunk_size) != (STEP_PX, CHUNK_SIZE):
        raise ValueError('Spacing evaluation requires a 2 px band and a 128-query chunk')
    with WideBandSpacingEvidence(model, collect_stats=collect_stats) as evidence, \
            entry.cache_context(model, spec) as cache, wide.fastpath_context(model, 'both') as fastpath:
        yield evidence, cache, fastpath


def run_evaluation(entry, model, postprocessor, loaded, spec):
    original_context = wide.experiment_context
    original_chunk = g5_wide_band._encode_chunk
    wide.experiment_context = experiment_context
    try:
        report = wide.run_evaluation(entry, model, postprocessor, loaded, spec, STEP_PX, CHUNK_SIZE)
    finally:
        wide.experiment_context = original_context
    report['chunk_restored'] = g5_wide_band._encode_chunk is original_chunk
    report['passed'] = report['passed'] and report['chunk_restored']
    return report


def run_benchmark(entry, model, postprocessor, spec):
    generator = torch.Generator(device='cuda:0').manual_seed(0)
    images = torch.rand(1, 3, 640, 640, device='cuda:0', generator=generator)
    sizes = torch.tensor([[640, 640]], device='cuda:0', dtype=torch.long)
    before_state, before_methods = wide.state_stamp(model), wide.restoration_stamp(model)
    original_chunk = g5_wide_band._encode_chunk
    forwards = 1 + wide.WARMUP + wide.ITERATIONS * wide.REPEATS
    cases = {}
    for name, context in (('wide_2px', wide.experiment_context), ('wide_2px_spacing', experiment_context)):
        print(f'Timing {name}', flush=True)
        with context(entry, model, spec, STEP_PX, CHUNK_SIZE, collect_stats=False) as contexts:
            timing = entry.time_precision(model, postprocessor, images, sizes, 'fp32',
                                          wide.WARMUP, wide.ITERATIONS, wide.REPEATS)
        execution = wide.execution_report(entry, contexts, forwards, forwards, CHUNK_SIZE)
        state_unchanged = wide.state_stamp(model) == before_state
        methods_restored = wide.restoration_stamp(model) == before_methods
        chunk_restored = g5_wide_band._encode_chunk is original_chunk
        cases[name] = dict(**timing, execution=execution, state_unchanged=state_unchanged,
            methods_restored=methods_restored, chunk_restored=chunk_restored,
            passed=timing['finite_outputs'] and state_unchanged and methods_restored and chunk_restored)
    reference = cases['wide_2px']['forward_and_postprocess']['mean_ms']
    corrected = cases['wide_2px_spacing']['forward_and_postprocess']['mean_ms']
    return dict(passed=all(case['passed'] for case in cases.values()), cases=cases,
        spacing_latency_change_pct=100 * (corrected - reference) / reference,
        timing_input='GPU-resident uniform random [1,3,640,640], seed 0', postprocess='native GPU',
        warmup=wide.WARMUP, iterations_per_round=wide.ITERATIONS, repeats=wide.REPEATS)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--phase', required=True, choices=('evaluate', 'benchmark'))
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError('Refusing to replace an existing result')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('Spacing evaluation requires one GPU process')
    spec = wide.archive.read_spec(args.model_spec)
    if Path(spec['source']) != ROOT:
        raise ValueError('Execute the runner from the selected frozen source')

    entry = wide.stage1.benchmark_entry()
    model, postprocessor, loaded = wide.stage1.prepare(entry, spec)
    model.float().requires_grad_(False)
    if args.phase == 'evaluate':
        report = run_evaluation(entry, model, postprocessor, loaded, spec)
    else:
        report = run_benchmark(entry, model, postprocessor, spec)
    report.update(phase=args.phase, step_px=STEP_PX, wide_chunk_size=CHUNK_SIZE,
        spacing_normal_tap_px=NORMAL_SPACING_PX, fallback_chunk_size=wide.BASELINE_CHUNK_SIZE,
        precision='fp32', world_size=1, requires_grad=False, trained=False, loaded=loaded,
        model_spec=spec, environment=wide.stage1.environment())
    report['passed'] = report['passed'] and loaded['strict_load']
    wide.archive.write_json(output, report)
    print(json.dumps(dict(phase=args.phase, passed=report['passed'], output=str(output),
        metric_points=report.get('metric_points'),
        spacing_latency_change_pct=report.get('spacing_latency_change_pct'))), flush=True)
    if not report['passed']:
        raise RuntimeError('Wide spacing validation failed; see the saved result')


if __name__ == '__main__':
    main()
