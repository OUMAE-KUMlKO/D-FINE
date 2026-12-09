#!/usr/bin/env python3
"""Evaluate or benchmark a paired adaptation checkpoint in FP32 on a single GPU."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import evaluate_shared_g5_archive as archive
from tools import profile_shared_g5_inference as stage1
from tools.evaluate_g5_wide_band import (
    BASELINE_CHUNK_SIZE, EVAL_BATCH_SIZE, ITERATIONS, REPEATS, VALIDATION_IMAGES, WARMUP,
    execution_report, experiment_context, validate_cache, validation_loader,
)
from tools.validate_shared_g5_fastpath import fastpath_effective, restoration_stamp, state_stamp

WIDE_STEP_PX, WIDE_CHUNK_SIZE = 2., 128


def paired_model_spec(base, checkpoint_path, checkpoint):
    arm = checkpoint.get('arm')
    if arm not in ('control', 'wide') or checkpoint.get('cache_mode') != 'shared_evidence':
        raise ValueError('Expected a control/wide checkpoint trained with shared evidence')
    evidence = dict(cache_mode='shared_evidence',
                    evidence_mode='wide_band' if arm == 'wide' else 'original',
                    wide_band_step_px=WIDE_STEP_PX if arm == 'wide' else None,
                    wide_chunk_size=WIDE_CHUNK_SIZE if arm == 'wide' else None)
    if any(checkpoint.get(key) != value for key, value in evidence.items()):
        raise ValueError('Checkpoint arm and trained evidence geometry disagree')
    scope = checkpoint.get('training_scope', {})
    expected_scope = dict(**evidence, decoder_parameters=8045086, g5_parameters=177670,
        all_batchnorm_statistics_frozen=True, checkpoint_strips=False, checkpoint_encoding=True)
    if not isinstance(scope, dict) or any(scope.get(key) != value for key, value in expected_scope.items()):
        raise ValueError('Checkpoint training scope differs from the paired decoder/G5 experiment')
    if (checkpoint.get('initialization_component') != 'ema'
            or checkpoint.get('evaluation_component') != 'model'
            or checkpoint.get('new_ema') is not False
            or Path(checkpoint.get('source_checkpoint', '')).resolve() != Path(base['checkpoint']).resolve()):
        raise ValueError('Expected the raw adapted model initialized from the selected EMA archive')
    state = checkpoint.get('model')
    if (base['expected_state_tensors'] != 1284 or not isinstance(state, dict) or len(state) != 1284
            or not all(isinstance(value, torch.Tensor) for value in state.values())):
        raise ValueError('Expected exactly 1284 tensors in the raw model component')
    epoch = checkpoint.get('epoch')
    if (type(epoch) is not int or epoch < 0 or checkpoint.get('completed_epochs') != epoch + 1
            or checkpoint.get('data_epoch') != 87 + epoch):
        raise ValueError('Expected a completed paired adaptation epoch')
    checkpoint_metadata = dict(arm=arm, epoch=epoch, completed_epochs=epoch + 1,
                               data_epoch=87 + epoch, **evidence)
    return dict(base, checkpoint=str(checkpoint_path.resolve()), component='model',
                expected_checkpoint_metadata=checkpoint_metadata)


def validate_original_counts(report, forwards, images):
    validate_cache(report, forwards)
    expected = images * math.ceil(300 / BASELINE_CHUNK_SIZE)
    for name in ('grid_sample_calls', 'strip_encoder_calls', 'edge_fusion_calls'):
        if report['layers'][0][name] != expected:
            raise ValueError(f'Original encoder {name} must be {expected} across {images} images')


def report_execution(entry, contexts, forwards, images):
    wide, diagnostic, fastpath = contexts
    if wide is not None:
        return execution_report(entry, contexts, forwards, images, WIDE_CHUNK_SIZE)
    cache = diagnostic.report()
    validate_original_counts(cache, forwards, images)
    fastpath = fastpath.report()
    if not fastpath_effective(fastpath, 'both', forwards, benchmark=True):
        raise ValueError('Both inference caches must be effective')
    return dict(cache=cache, fastpath=fastpath, wide_band=None,
                original_sampling_points=images * 300 * 4 * 33 * 5 * 7)


def run_evaluation(entry, model, postprocessor, spec, evidence, paired_initial):
    from src.solver.det_engine import evaluate

    cfg, loader = validation_loader(spec, batch_size=EVAL_BATCH_SIZE, workers=4)
    device = torch.device('cuda:0')
    criterion = cfg.criterion.to(device).eval()
    evaluator = cfg.evaluator
    if tuple(evaluator.iou_types) != ('bbox',):
        raise ValueError('Expected the native COCO bbox evaluator')
    before_state, before_methods = state_stamp(model), restoration_stamp(model)
    step = WIDE_STEP_PX if evidence == 'wide' else None
    with (experiment_context(entry, model, spec, step, WIDE_CHUNK_SIZE, collect_stats=False) as contexts,
          torch.inference_mode(), torch.autocast('cuda', enabled=False)):
        raw, _ = evaluate(model, criterion, postprocessor, loader, evaluator, device,
            epoch=spec['expected_checkpoint_metadata']['data_epoch'], use_wandb=False)
    execution = report_execution(entry, contexts, len(loader), VALIDATION_IMAGES)
    state_unchanged = state_stamp(model) == before_state
    methods_restored = restoration_stamp(model) == before_methods
    metrics = list(map(float, raw['coco_eval_bbox']))
    names = archive.METRIC_NAMES
    if len(metrics) != len(names) or not all(map(math.isfinite, metrics)):
        raise ValueError('Expected twelve finite COCO bbox metrics')

    def delta(reference):
        return dict(zip(names, [100 * (a - b) for a, b in zip(metrics, reference)]))

    initial_arm = 'wide' if evidence == 'wide' else 'control'
    return dict(passed=state_unchanged and methods_restored, metrics=dict(zip(names, metrics)),
        metric_points=dict(zip(names, [100 * value for value in metrics])),
        same_fp32_initial_metrics=paired_initial,
        delta_from_same_fp32_initial_control_points=delta(paired_initial['control']),
        delta_from_same_fp32_initial_evidence_points=delta(paired_initial[initial_arm]),
        delta_from_historical_archived_ema_points=delta(spec['expected_metrics']),
        images=VALIDATION_IMAGES, batch_size=EVAL_BATCH_SIZE, execution=execution,
        state_unchanged=state_unchanged, methods_restored=methods_restored)


def run_benchmark(entry, model, postprocessor, spec, evidence):
    generator = torch.Generator(device='cuda:0').manual_seed(0)
    images = torch.rand(1, 3, 640, 640, device='cuda:0', generator=generator)
    sizes = torch.tensor([[640, 640]], device='cuda:0', dtype=torch.long)
    forwards = 1 + WARMUP + ITERATIONS * REPEATS
    before_state, before_methods = state_stamp(model), restoration_stamp(model)
    cases = {}
    for name in dict.fromkeys((evidence, 'original')):
        step = WIDE_STEP_PX if name == 'wide' else None
        torch.cuda.empty_cache()
        with experiment_context(entry, model, spec, step, WIDE_CHUNK_SIZE, collect_stats=False) as contexts:
            timing = entry.time_precision(model, postprocessor, images, sizes, 'fp32',
                                          WARMUP, ITERATIONS, REPEATS)
            timing['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        state_unchanged = state_stamp(model) == before_state
        methods_restored = restoration_stamp(model) == before_methods
        execution = report_execution(entry, contexts, forwards, forwards)
        cases[name] = dict(**timing, execution=execution, state_unchanged=state_unchanged,
            methods_restored=methods_restored, passed=state_unchanged and methods_restored and timing['finite_outputs'])
        if not cases[name]['passed']:
            break
    delta = None
    if len(cases) == 2:
        original_ms = cases['original']['forward_and_postprocess']['mean_ms']
        wide_ms = cases['wide']['forward_and_postprocess']['mean_ms']
        delta = 100 * (original_ms - wide_ms) / original_ms
    return dict(passed=all(case['passed'] for case in cases.values()), cases=cases,
        same_weights_original_latency_reduction_pct=delta, batch_size=1, resolution=640,
        timing_input='GPU-resident uniform random batch, seed 0', postprocess='native GPU',
        warmup=WARMUP, iterations_per_round=ITERATIONS, repeats=REPEATS)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--evidence', required=True, choices=('wide', 'original'))
    parser.add_argument('--phase', required=True, choices=('evaluate', 'benchmark'))
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError('Refusing to replace an existing acceptance result')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('Adaptation acceptance requires one GPU process')
    base = archive.read_spec(args.model_spec)
    if Path(base['source']) != ROOT:
        raise ValueError('Execute the acceptance runner from the selected frozen source')
    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    spec = paired_model_spec(base, checkpoint_path, checkpoint)
    paired_initial = checkpoint.get('initialization', {}).get('reference_metrics_by_arm', {})
    if args.phase == 'evaluate':
        for arm in ('control', 'wide'):
            reference = paired_initial.get(arm, [])
            archive.compare_metrics(reference, reference)
    del checkpoint
    entry = stage1.benchmark_entry()
    model, postprocessor, loaded = stage1.prepare(entry, spec)
    model.float().requires_grad_(False)
    if args.phase == 'evaluate':
        report = run_evaluation(entry, model, postprocessor, spec, args.evidence, paired_initial)
    else:
        report = run_benchmark(entry, model, postprocessor, spec, args.evidence)
    is_wide = args.evidence == 'wide'
    report.update(phase=args.phase, evidence=args.evidence, step_px=WIDE_STEP_PX if is_wide else None,
        wide_chunk_size=WIDE_CHUNK_SIZE if is_wide else None, original_chunk_size=BASELINE_CHUNK_SIZE,
        precision='fp32', world_size=1, requires_grad=False, trained=True, loaded=loaded,
        model_spec=spec, initialization_checkpoint=base['checkpoint'], environment=stage1.environment())
    archive.write_json(output, report)
    print(json.dumps(dict(output=str(output), phase=args.phase, passed=report['passed'],
                          evidence=args.evidence, metric_points=report.get('metric_points'))), flush=True)
    if not report['passed']:
        raise RuntimeError('Adaptation acceptance failed; see the saved result')


if __name__ == '__main__':
    main()
