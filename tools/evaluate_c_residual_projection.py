#!/usr/bin/env python3
"""Evaluate C32+16 or time three projections with the same frozen wide G5 detector."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import evaluate_g5_wide_band as wide
from tools.diagnose_c_g5_projection import reuse_c_projection
from tools.g5_c_residual_projection import EXTRA_CHANNELS, reuse_c_residual_projection

CASES = ('wide', 'c32', 'c32_plus_16')
STEP_PX, CHUNK_SIZE = 2., 128


def projection_context(case, model, artifact):
    if case == 'wide':
        return nullcontext()
    affine = artifact['activation_ridge_affine']
    if case == 'c32':
        return reuse_c_projection(model, affine)
    return reuse_c_residual_projection(model, affine, artifact['residual_basis_16'],
                                       artifact['fit_residual_mean'])


def check_projection_calls(case, counts, forwards):
    if case == 'wide':
        return
    expected = dict(c_projections=forwards, g5_reconstructions=forwards)
    if case == 'c32_plus_16':
        expected.update(forwards=forwards, supplemental_projections=forwards)
    if counts != expected:
        raise RuntimeError(f'{case}: expected one reconstruction per forward, got {counts}')


def run_evaluation(entry, model, postprocessor, loaded, spec, artifact):
    before_state, before_methods = wide.state_stamp(model), wide.restoration_stamp(model)
    with projection_context('c32_plus_16', model, artifact) as counts:
        result = wide.run_evaluation(entry, model, postprocessor, loaded, spec, STEP_PX, CHUNK_SIZE)
    check_projection_calls('c32_plus_16', counts, wide.VALIDATION_IMAGES // wide.EVAL_BATCH_SIZE)
    unchanged = wide.state_stamp(model) == before_state
    restored = wide.restoration_stamp(model) == before_methods
    result.update(passed=result['passed'] and unchanged and restored, projection='c32_plus_16',
        projection_calls=counts, post_context_weights_unchanged=unchanged, post_context_methods_restored=restored)
    return result


def run_benchmark(entry, model, postprocessor, spec, artifact):
    _, loader = wide.validation_loader(spec, batch_size=1, workers=0)
    images, targets = next(iter(loader))
    sizes = targets[0]['orig_size'].unsqueeze(0)
    if images.shape != (1, 3, 640, 640) or sizes.shape != (1, 2):
        raise ValueError('Expected one native 640px validation image and its original size')
    images, sizes = images.cuda(), sizes.cuda()
    baseline_state, baseline_methods = wide.state_stamp(model), wide.restoration_stamp(model)
    forwards = 1 + wide.WARMUP + wide.ITERATIONS * wide.REPEATS
    cases = {}
    for case in CASES:
        torch.cuda.empty_cache()
        with (projection_context(case, model, artifact) as counts,
              wide.experiment_context(entry, model, spec, STEP_PX, CHUNK_SIZE, collect_stats=False) as contexts):
            timing = entry.time_precision(model, postprocessor, images, sizes, 'fp32',
                                          wide.WARMUP, wide.ITERATIONS, wide.REPEATS)
            timing['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        check_projection_calls(case, counts, forwards)
        execution = wide.execution_report(entry, contexts, forwards, forwards, CHUNK_SIZE)
        unchanged = wide.state_stamp(model) == baseline_state
        restored = wide.restoration_stamp(model) == baseline_methods
        cases[case] = dict(**timing, execution=execution, projection_calls=counts,
            state_unchanged=unchanged, methods_restored=restored,
            passed=unchanged and restored and timing['finite_outputs'])
        if not cases[case]['passed']:
            raise RuntimeError(f'{case}: benchmark failed its output or restoration checks')
    mean_ms = {case: result['forward_and_postprocess']['mean_ms'] for case, result in cases.items()}
    return dict(passed=True, cases=cases, measurement_order=CASES, mean_forward_and_postprocess_ms=mean_ms,
        mean_latency_reduction_vs_wide_pct={case: 100 * (mean_ms['wide'] - mean_ms[case]) / mean_ms['wide']
                                           for case in CASES[1:]},
        image_id=int(targets[0]['image_id']), orig_size_wh=sizes.cpu().flatten().tolist(),
        batch_size=1, input_size=[640, 640], warmup=wide.WARMUP, iterations_per_round=wide.ITERATIONS,
        repeats=wide.REPEATS, precision='fp32', postprocessing='native GPU')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--projection-report', required=True)
    parser.add_argument('--phase', required=True, choices=('evaluate', 'benchmark'))
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('Projection evaluation requires one GPU process')
    spec = wide.archive.read_spec(args.model_spec)
    path = Path(args.projection_report).resolve()
    artifact = json.loads(path.read_text())
    artifact_spec = artifact['model_spec']
    if (Path(spec['source']) != ROOT or Path(artifact_spec['checkpoint']).resolve() != Path(spec['checkpoint'])
            or artifact_spec['component'] != spec['component']
            or len(artifact['fit']['image_ids']) != 64 or len(artifact['holdout']['image_ids']) != 32
            or set(artifact['fit']['image_ids']).intersection(artifact['holdout']['image_ids'])):
        raise ValueError('Expected the same frozen EMA and a disjoint 64/32-image projection calibration')
    entry = wide.stage1.benchmark_entry()
    model, postprocessor, loaded = wide.stage1.prepare(entry, spec)
    model.float().requires_grad_(False)
    if args.phase == 'evaluate':
        report = run_evaluation(entry, model, postprocessor, loaded, spec, artifact)
    else:
        report = run_benchmark(entry, model, postprocessor, spec, artifact)
    report.update(phase=args.phase, frozen_detector=True, extra_projection_channels=EXTRA_CHANNELS,
        downstream_g5_channels=64, projection_report=str(path), loaded=loaded, model_spec=spec,
        environment=wide.stage1.environment(), step_px=STEP_PX, wide_chunk_size=CHUNK_SIZE,
        interpretation='Reuse only the C32 projected spatial map; preserve native C and G5 sampling')
    wide.archive.write_json(output, report)
    print(json.dumps(dict(passed=report['passed'], output=str(output),
        metric_points=report.get('metric_points'), mean_ms=report.get('mean_forward_and_postprocess_ms'))), flush=True)
    if not report['passed']:
        raise RuntimeError('C residual projection diagnostic failed; see the saved report')


if __name__ == '__main__':
    main()
