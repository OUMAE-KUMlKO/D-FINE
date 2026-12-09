#!/usr/bin/env python3
"""Probe the wide-band G5 prototype and measure its zero-adaptation COCO AP."""

import argparse
from contextlib import contextmanager, nullcontext
import itertools
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import evaluate_shared_g5_archive as archive
from tools import profile_shared_g5_inference as stage1
from tools.validate_shared_g5_fastpath import (
    fastpath_context, fastpath_effective, restoration_stamp, state_stamp,
)


WIDE_CASES = {'wide_1': 1., 'wide_2': 2., 'wide_8_3': 8 / 3}
TIMING_CASES = {'baseline_begin': None, **WIDE_CASES, 'baseline_end': None}
PREDICTIONS = ('pred_boxes', 'pred_logits')
WARMUP, ITERATIONS, REPEATS = 30, 100, 3
VALIDATION_IMAGES, EVAL_BATCH_SIZE = 548, 4
BASELINE_CHUNK_SIZE = 32


def select_step(timings):
    def latency(name):
        return timings[name]['forward_and_postprocess']['mean_ms']

    eligible = [name for name in WIDE_CASES if timings[name]['passed']
                and math.isfinite(latency(name)) and latency(name) > 0]
    if not eligible:
        raise ValueError('No valid wide-band timing candidate')
    name = min(eligible, key=latency)
    baseline = min(('baseline_begin', 'baseline_end'), key=latency)
    return dict(case=name, step_px=timings[name]['step_px'], mean_ms=latency(name),
                wide_chunk_size=timings[name]['wide_chunk_size'],
                reference_baseline=baseline, reference_mean_ms=latency(baseline),
                latency_reduction_pct=100 * (latency(baseline) - latency(name)) / latency(baseline))


def tensor_difference(reference, candidate, feature=False, atol=None):
    if reference.shape != candidate.shape:
        raise ValueError('Comparison tensor shape changed')
    if not bool(torch.isfinite(reference).all() and torch.isfinite(candidate).all()):
        raise ValueError('Comparison requires finite tensors')
    left, right = reference.flatten(), candidate.flatten()
    diff = (left - right).abs()
    result = dict(finite=True, exact=torch.equal(reference, candidate),
                  mean_abs=float(diff.mean()), max_abs=float(diff.max()))
    if feature:
        scale = left.norm().clamp_min(torch.finfo(left.dtype).eps)
        result.update(relative_rmse=float(diff.norm() / scale),
                      cosine_similarity=float(F.cosine_similarity(left, right, dim=0)))
    if atol is not None:
        result.update(close=torch.allclose(left, right, atol=atol, rtol=1e-5), atol=atol, rtol=1e-5)
    return result


def validate_cache(report, forwards):
    if (report['mode'] != 'shared_evidence' or report['forwards'] != forwards
            or len(report['layers']) != 6):
        raise ValueError('Shared evidence must cover every forward and all six G5 layers')
    for index, layer in enumerate(report['layers']):
        first = forwards if index == 0 else 0
        later = forwards - first
        expected = dict(head_calls=forwards, query_projection_calls=forwards,
                        score_head_calls=forwards, grid_builds=first, grid_cache_hits=later,
                        projection_calls=first, projection_skips=later,
                        encode_calls=first, evidence_cache_hits=later)
        for name in ('grid_sample_calls', 'strip_encoder_calls', 'edge_fusion_calls'):
            if index == 0:
                if layer[name] < forwards:
                    raise ValueError(f'G5 layer {index}: missing {name}')
            else:
                expected[name] = 0
        for name, value in expected.items():
            if layer.get(name) != value:
                raise ValueError(f'G5 layer {index}: {name}={layer.get(name)}, expected {value}')


@contextmanager
def experiment_context(entry, model, spec, step_px, wide_chunk_size, collect_stats=True):
    wide = nullcontext()
    if step_px is not None:
        prototype = archive.frozen_module('tools.g5_wide_band', ROOT)
        wide = prototype.WideBandEvidence(model, step_px, collect_stats=collect_stats,
                                          wide_chunk_size=wide_chunk_size)
    # Install the wide encoder before cache instrumentation so cached evidence is pre-gate.
    with wide as evidence, entry.cache_context(model, spec) as cache, \
            fastpath_context(model, 'both') as fastpath:
        yield evidence, cache, fastpath


def execution_report(entry, contexts, forwards, images, wide_chunk_size):
    evidence, diagnostic, fastpath = contexts
    cache = diagnostic.report()
    if evidence is None:
        entry.validate_shared_counts(cache, forwards, chunks_per_forward=10)
        wide_band = None
    else:
        validate_cache(cache, forwards)
        wide_band = evidence.report()
        if (wide_band['wide_chunk_size'] != wide_chunk_size
                or wide_band['fallback_chunk_size'] != BASELINE_CHUNK_SIZE):
            raise ValueError('Wide-band or fallback execution used an unexpected chunk size')
        total = images * 300
        encoded, fallback = wide_band['encoded_queries'], wide_band['fallback_queries']
        if (wide_band['forwards'] != forwards or wide_band['encode_calls'] != forwards
                or wide_band['total_queries'] != total or encoded + fallback != total
                or sum(wide_band['bucket_queries'].values()) != encoded):
            raise ValueError(f'Wide-band accounting does not cover {total} queries')
        wide_band.update(fallback_fraction=fallback / total,
                         actual_sampling_points=wide_band['padded_points'] + wide_band['fallback_points'])
    support_and_zero = fastpath.report()
    if not fastpath_effective(support_and_zero, 'both', forwards, benchmark=True):
        raise ValueError('The support and zero caches must both be effective')
    return dict(cache=cache, fastpath=support_and_zero, wide_band=wide_band,
                original_sampling_points=images * 300 * 4 * 33 * 5 * 7)


@contextmanager
def capture_evidence(model):
    head_module = sys.modules[type(model.refiner.heads[0]).__module__]
    original = head_module.encode_distribution_candidates
    captures = []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        captures.append(result)
        return result

    head_module.encode_distribution_candidates = capture
    try:
        yield captures
    finally:
        head_module.encode_distribution_candidates = original


def validation_loader(spec, batch_size, workers):
    from src.core import YAMLConfig

    cfg = YAMLConfig(spec['config'])
    config = cfg.yaml_cfg['val_dataloader']
    config.pop('batch_size', None)
    config.update(total_batch_size=batch_size, num_workers=workers, shuffle=False, drop_last=False)
    loader = cfg.val_dataloader
    if len(loader.dataset) != VALIDATION_IMAGES or loader.batch_size != batch_size or loader.drop_last:
        raise ValueError(f'Expected all {VALIDATION_IMAGES} native validation images')
    return cfg, loader


def probe_forward(entry, model, spec, images, step_px, wide_chunk_size=BASELINE_CHUNK_SIZE, capture=True):
    snapshot_context = capture_evidence(model) if capture else nullcontext()
    with experiment_context(entry, model, spec, step_px, wide_chunk_size) as contexts:
        # Install capture last to see the shared result returned to each of the six heads.
        with snapshot_context as captured:
            output = model(images)
        entry.validate_predictions(output)
        snapshot = {name: output[name].detach().cpu() for name in PREDICTIONS}
        if capture:
            if (len(captured) != 6 or any(tensor is not captured[0] for tensor in captured)
                    or captured[0].shape != (300, 4, 33, 64)
                    or not bool(torch.isfinite(captured[0]).all())):
                raise ValueError('Expected one finite [300, 4, 33, 64] evidence tensor shared by six heads')
            snapshot['pre_gate_evidence'] = captured[0].detach().cpu()
    return snapshot, execution_report(entry, contexts, forwards=1, images=1, wide_chunk_size=wide_chunk_size)


def run_probe(entry, model, postprocessor, spec, wide_chunk_size):
    _, loader = validation_loader(spec, batch_size=1, workers=0)
    before_state, before_context = state_stamp(model), restoration_stamp(model)
    comparisons = []
    with torch.inference_mode():
        for images, targets in itertools.islice(loader, 4):
            if images.shape != (1, 3, 640, 640):
                raise ValueError('Expected native batch1 640x640 validation images')
            images = images.cuda()
            image_id = int(targets[0]['image_id'].item())
            print(f'Probe image {image_id} ({len(comparisons) + 1}/4)', flush=True)
            baseline, baseline_execution = probe_forward(entry, model, spec, images, None)
            cases = {}
            for name, step_px in WIDE_CASES.items():
                candidate, execution = probe_forward(entry, model, spec, images, step_px, wide_chunk_size)
                chunk_comparison = None
                chunk_close = True
                if wide_chunk_size != BASELINE_CHUNK_SIZE:
                    reference, _ = probe_forward(entry, model, spec, images, step_px)
                    differences = {
                        key: tensor_difference(reference[key], value, feature=key == 'pre_gate_evidence',
                                               atol=1e-4 if key == 'pred_logits' else 1e-5)
                        for key, value in candidate.items()
                    }
                    chunk_close = all(row['close'] for row in differences.values())
                    chunk_comparison = dict(reference_chunk_size=BASELINE_CHUNK_SIZE,
                                            differences=differences, passed=chunk_close)
                restored, _ = probe_forward(entry, model, spec, images, None, capture=False)
                after = {key: tensor_difference(baseline[key], restored[key]) for key in PREDICTIONS}
                exact = all(row['exact'] for row in after.values())
                methods_restored = restoration_stamp(model) == before_context
                weights_unchanged = state_stamp(model) == before_state
                cases[name] = dict(step_px=step_px, wide_chunk_size=wide_chunk_size,
                                   finite_outputs=True, ordinary_queries=300,
                                   pre_gate_shared_by_all_heads=True, execution=execution,
                                   differences={key: tensor_difference(baseline[key], value,
                                                feature=key == 'pre_gate_evidence')
                                                for key, value in candidate.items()},
                                   restoration=dict(predictions=after, exact=exact,
                                                    methods_restored=methods_restored,
                                                    state_unchanged=weights_unchanged),
                                   chunk_comparison=chunk_comparison,
                                   passed=exact and methods_restored and weights_unchanged and chunk_close)
                wide_band = execution['wide_band']
                print(json.dumps(dict(image_id=image_id, case=name, step_px=step_px,
                                      wide_chunk_size=wide_chunk_size, chunk_close=chunk_close,
                                      fallback_fraction=wide_band['fallback_fraction'],
                                      bucket_queries=wide_band['bucket_queries'], restored=exact)), flush=True)
            comparisons.append(dict(image_id=image_id, baseline_execution=baseline_execution, cases=cases))
    comparisons_passed = len(comparisons) == 4 and all(
        case['passed'] for image in comparisons for case in image['cases'].values())
    report = dict(images=comparisons, passed=False, comparisons_passed=comparisons_passed,
                  protocol=dict(precision='fp32', ordinary_queries=300, chunk_size=BASELINE_CHUNK_SIZE,
                                fallback_chunk_size=BASELINE_CHUNK_SIZE, wide_chunk_size=wide_chunk_size,
                                comparison_images='first four native 640x640 validation images',
                                relative_rmse='RMSE(candidate-reference)/RMS(reference)',
                                timing_input='GPU-resident uniform random [1,3,640,640], seed 0',
                                warmup=WARMUP, iterations_per_round=ITERATIONS, repeats=REPEATS,
                                selection='lowest wide mean forward+postprocessing time',
                                accuracy_evaluated=False))
    if not comparisons_passed:
        return report

    generator = torch.Generator(device='cuda:0').manual_seed(0)
    images = torch.rand(1, 3, 640, 640, device='cuda:0', generator=generator)
    sizes = torch.tensor([[640, 640]], device='cuda:0', dtype=torch.long)
    report['timings'] = timings = {}
    forwards = 1 + WARMUP + ITERATIONS * REPEATS
    for name, step_px in TIMING_CASES.items():
        print(f'Timing {name}', flush=True)
        with experiment_context(entry, model, spec, step_px, wide_chunk_size, collect_stats=False) as contexts:
            result = entry.time_precision(model, postprocessor, images, sizes, 'fp32',
                                          WARMUP, ITERATIONS, REPEATS)
        result['execution'] = execution_report(entry, contexts, forwards, forwards, wide_chunk_size)
        methods_restored = restoration_stamp(model) == before_context
        weights_unchanged = state_stamp(model) == before_state
        result.update(step_px=step_px, wide_chunk_size=wide_chunk_size if step_px is not None else None,
                      methods_restored=methods_restored,
                      state_unchanged=weights_unchanged,
                      passed=methods_restored and weights_unchanged and result['finite_outputs'])
        timings[name] = result
        wide_band = result['execution']['wide_band']
        print(json.dumps(dict(case=name, step_px=step_px,
                              fallback_fraction=wide_band['fallback_fraction'] if wide_band else None,
                              **result['forward_and_postprocess'])), flush=True)
    report['passed'] = all(row['passed'] for row in timings.values())
    if report['passed']:
        report['selection'] = select_step(timings)
    return report


def run_evaluation(entry, model, postprocessor, loaded, spec, step_px, wide_chunk_size):
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate

    if dist_utils.get_world_size() != 1:
        raise ValueError('Wide-band zero-adaptation evaluation uses one GPU process')
    cfg, loader = validation_loader(spec, batch_size=EVAL_BATCH_SIZE, workers=4)
    device = torch.device('cuda:0')
    criterion = cfg.criterion.to(device).eval()
    evaluator = cfg.evaluator
    if evaluator.iou_types != ('bbox',) and evaluator.iou_types != ['bbox']:
        raise ValueError('Expected the native COCO bbox evaluator')
    before_state, before_context = state_stamp(model), restoration_stamp(model)
    epoch = loaded.get('checkpoint_metadata', {}).get('epoch', -1)
    with experiment_context(entry, model, spec, step_px, wide_chunk_size, collect_stats=False) as contexts, \
            torch.inference_mode(), torch.autocast('cuda', enabled=False):
        metrics, _ = evaluate(model, criterion, postprocessor, loader, evaluator,
                              device, epoch=epoch, use_wandb=False)
    execution = execution_report(entry, contexts, len(loader), VALIDATION_IMAGES, wide_chunk_size)
    actual = [float(value) for value in metrics['coco_eval_bbox']]
    expected = spec['expected_metrics']
    names = archive.METRIC_NAMES
    if len(actual) != len(names) or not all(math.isfinite(value) for value in actual):
        raise ValueError('Expected twelve finite COCO bbox metrics')
    state_unchanged = state_stamp(model) == before_state
    methods_restored = restoration_stamp(model) == before_context
    return dict(passed=state_unchanged and methods_restored, phase='evaluate', step_px=step_px,
                methods_restored=methods_restored, state_unchanged=state_unchanged,
                metrics=dict(zip(names, actual)), expected_metrics=dict(zip(names, expected)),
                metric_points=dict(zip(names, [100 * value for value in actual])),
                delta_points=dict(zip(names, [100 * (a - b) for a, b in zip(actual, expected)])),
                execution=execution, images=VALIDATION_IMAGES, batch_size=EVAL_BATCH_SIZE,
                world_size=1, precision='fp32', chunk_size=BASELINE_CHUNK_SIZE, trained=False,
                fallback_chunk_size=BASELINE_CHUNK_SIZE, wide_chunk_size=wide_chunk_size,
                interpretation='Compatibility with retained EMA weights at zero training steps')


def positive_chunk_size(value):
    if type(value) is not int or value <= 0:
        raise ValueError('Wide chunk size must be a positive integer')
    return value


def evaluation_case(selection_file, step_px, wide_chunk_size):
    if step_px is None or (wide_chunk_size is None and selection_file.exists()):
        selected = json.loads(selection_file.read_text())
        selected_chunk = positive_chunk_size(selected.get('wide_chunk_size', BASELINE_CHUNK_SIZE))
        if step_px is None:
            step_px = selected['step_px']
            if wide_chunk_size is not None and wide_chunk_size != selected_chunk:
                raise ValueError('Explicit chunk differs from selected wide chunk; also specify --step-px')
        if wide_chunk_size is None:
            wide_chunk_size = selected_chunk
    if step_px not in WIDE_CASES.values():
        raise ValueError('Evaluation step must be one of 1, 2, or 8/3 pixels')
    if wide_chunk_size is None:
        wide_chunk_size = BASELINE_CHUNK_SIZE
    return step_px, positive_chunk_size(wide_chunk_size)


def main(args):
    output = Path(args.output).resolve()
    selection_file = output.with_name('selected.json')
    if output.exists() or (args.phase == 'probe' and selection_file.exists()):
        raise ValueError('Refusing to replace an existing result')
    spec = archive.read_spec(args.model_spec)
    if Path(spec['source']) != ROOT:
        raise ValueError('Execute the runner from the selected frozen source')
    step_px, wide_chunk_size = args.step_px, args.wide_chunk_size
    if args.phase == 'probe':
        if step_px is not None or output == selection_file:
            raise ValueError('Probe measures all steps and writes a separate selected.json')
        wide_chunk_size = (BASELINE_CHUNK_SIZE if wide_chunk_size is None else positive_chunk_size(wide_chunk_size))
    else:
        step_px, wide_chunk_size = evaluation_case(selection_file, step_px, wide_chunk_size)

    entry = stage1.benchmark_entry()
    model, postprocessor, loaded = stage1.prepare(entry, spec)
    if args.phase == 'probe':
        report = run_probe(entry, model, postprocessor, spec, wide_chunk_size)
    else:
        report = run_evaluation(entry, model, postprocessor, loaded, spec, step_px, wide_chunk_size)
    report.update(phase=args.phase, loaded=loaded, model_spec=spec, environment=stage1.environment())
    report['passed'] = report['passed'] and loaded['strict_load']
    archive.write_json(output, report)
    print(json.dumps(dict(phase=args.phase, passed=report['passed'], output=str(output))), flush=True)
    if not report['passed']:
        raise RuntimeError('Wide-band validation failed; see the saved result')
    if args.phase == 'probe':
        archive.write_json(selection_file, report['selection'])
        print(json.dumps(report['selection']), flush=True)
    else:
        print(json.dumps(dict(points=report['metric_points'], delta_points=report['delta_points'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=('probe', 'evaluate'))
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--step-px', type=float, help='Evaluation step. Defaults to sibling selected.json.')
    parser.add_argument('--wide-chunk-size', type=int,
                        help='Wide-band query chunk size. Probe defaults to 32; evaluation inherits selection.')
    arguments = parser.parse_args()
    try:
        main(arguments)
    except Exception as error:
        archive.write_json(Path(arguments.output).resolve().with_suffix('.failure.json'),
                           dict(passed=False, phase=arguments.phase, error=repr(error)))
        raise
