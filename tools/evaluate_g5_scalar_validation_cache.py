#!/usr/bin/env python3
"""Verify exactness and bracket the latency of G5 fixed-scalar validity caching."""
import argparse
from contextlib import contextmanager, nullcontext
import itertools
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import evaluate_g5_wide_band as wide
from tools.evaluate_g5_wide_adaptation import paired_model_spec
from tools.g5_scalar_validation_cache import G5ScalarValidationCache

STEP_PX, CHUNK_SIZE, SAVE_THRESHOLD_PCT = 2., 128, .5


def methods_stamp(model):
    module = sys.modules[type(model.refiner.heads[0]).__module__]
    prediction = sys.modules[module.PredictionStripHead.__module__]
    return wide.restoration_stamp(model), prediction._distribution_scalar_valid


@contextmanager
def contexts(entry, model, spec, cache):
    with wide.experiment_context(entry, model, spec, STEP_PX, CHUNK_SIZE, collect_stats=False) as evidence:
        with G5ScalarValidationCache(model) if cache else nullcontext() as source:
            yield evidence, source


def validated_counts(entry, active, forwards, images):
    evidence, source = active
    report = wide.execution_report(entry, evidence, forwards, images, CHUNK_SIZE)
    if source is not None:
        actual = source.report()
        expected = dict(calls=6 * forwards, builds=forwards, cache_hits=5 * forwards, bypasses=0)
        if actual != dict(forwards=forwards, scalar_valid=expected):
            raise RuntimeError(f'Unexpected scalar validity counters: {actual}')
        report['scalar_validation_cache'] = actual
    return report


def probe_forward(entry, model, spec, images, cache):
    with (contexts(entry, model, spec, cache) as active, wide.capture_evidence(model) as captured,
          torch.inference_mode(), torch.autocast('cuda', enabled=False)):
        outputs = model(images)
    entry.validate_predictions(outputs)
    if (len(captured) != 6 or any(value is not captured[0] for value in captured)
            or captured[0].shape != (300, 4, 33, 64) or not bool(torch.isfinite(captured[0]).all())):
        raise RuntimeError('Expected one finite pre-gate G5 tensor reused by all six heads')
    snapshot = {key: outputs[key].detach().cpu() for key in wide.PREDICTIONS}
    snapshot['pre_gate_evidence'] = captured[0].detach().cpu()
    return snapshot, validated_counts(entry, active, 1, 1)


def run_probe(entry, model, spec, inputs, restored):
    results = []
    for images, _sizes, image_id in inputs:
        baseline, _ = probe_forward(entry, model, spec, images, False)
        cached, execution = probe_forward(entry, model, spec, images, True)
        compared = {name: wide.tensor_difference(baseline[name], value) for name, value in cached.items()}
        if not restored() or not all(info['exact'] for info in compared.values()):
            raise RuntimeError(f'Cached output or detector state changed for image {image_id}: {compared}')
        results.append(dict(image_id=image_id, differences=compared, execution=execution))
    return results


def run_benchmark(entry, model, postprocessor, spec, image, sizes, restored):
    total_forwards = 1 + wide.WARMUP + wide.ITERATIONS * wide.REPEATS
    cases = {}
    for name, enabled in (('wide_begin', False), ('cached', True), ('wide_end', False)):
        with contexts(entry, model, spec, enabled) as active:
            timing = entry.time_precision(model, postprocessor, image, sizes, 'fp32',
                                          wide.WARMUP, wide.ITERATIONS, wide.REPEATS)
            timing['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        cases[name] = dict(**timing, execution=validated_counts(entry, active, total_forwards, total_forwards))
        if not restored():
            raise RuntimeError(f'Model restoration failed after {name}')
        print(json.dumps(dict(case=name, mean_ms=timing['forward_and_postprocess']['mean_ms'])), flush=True)
    means = {name: row['forward_and_postprocess']['mean_ms'] for name, row in cases.items()}
    baseline = min(('wide_begin', 'wide_end'), key=means.get)
    improvement = 100 * (means[baseline] - means['cached']) / means[baseline]
    return dict(cases=cases, mean_ms=means, conservative_baseline=baseline,
                latency_reduction_pct=improvement, threshold_pct=SAVE_THRESHOLD_PCT,
                warmup=wide.WARMUP, iterations_per_round=wide.ITERATIONS, repeats=wide.REPEATS)


def count_scalar_sync(entry, model, spec, image):
    head_module = sys.modules[type(model.refiner.heads[0]).__module__]
    cls = head_module.PredictionStripHead
    saved = vars(cls)['_distribution_geometry']
    original = cls._distribution_geometry
    repeats = 2
    result = {}

    def marked(*args, **kwargs):
        with torch.profiler.record_function('g5_fixed_scalar_geometry'):
            return original(*args, **kwargs)

    for case, enabled in (('wide', False), ('cached', True)):
        with contexts(entry, model, spec, enabled) as active:
            cls._distribution_geometry = staticmethod(marked)
            try:
                with torch.inference_mode(), torch.autocast('cuda', enabled=False):
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                           torch.profiler.ProfilerActivity.CUDA]) as profile:
                        for _ in range(repeats):
                            model(image)
                counts = dict(geometry_ranges=0, local_scalar_dense=0, stream_synchronize=0)
                for event in profile.events():
                    if event.name != 'g5_fixed_scalar_geometry':
                        continue
                    counts['geometry_ranges'] += 1
                    pending = [event]
                    while pending:
                        current = pending.pop()
                        if current.name == 'aten::_local_scalar_dense':
                            counts['local_scalar_dense'] += 1
                        if current.name == 'cudaStreamSynchronize':
                            counts['stream_synchronize'] += 1
                        pending.extend(current.cpu_children)
                del profile
            finally:
                cls._distribution_geometry = saved
        result[case] = dict(per_forward={name: value / repeats for name, value in counts.items()},
                            execution=validated_counts(entry, active, repeats, repeats))
    if (result['wide']['per_forward']['geometry_ranges'] != 6
            or result['cached']['per_forward']['geometry_ranges'] != 6
            or result['wide']['per_forward']['local_scalar_dense'] != 18
            or result['cached']['per_forward']['local_scalar_dense'] != 3):
        raise RuntimeError(f'Expected eighteen to three scalar reads: {result}')
    return result


def run_accuracy(entry, model, postprocessor, spec, reference, restored):
    from src.solver.det_engine import evaluate

    cfg, loader = wide.validation_loader(spec, batch_size=wide.EVAL_BATCH_SIZE, workers=4)
    device = torch.device('cuda:0')
    criterion = cfg.criterion.to(device).eval()
    evaluator = cfg.evaluator
    if tuple(evaluator.iou_types) != ('bbox',):
        raise ValueError('Expected native COCO bbox evaluation')
    with (contexts(entry, model, spec, True) as active,
          torch.inference_mode(), torch.autocast('cuda', enabled=False)):
        raw, _ = evaluate(model, criterion, postprocessor, loader, evaluator, device,
            epoch=spec['expected_checkpoint_metadata']['data_epoch'], use_wandb=False)
    execution = validated_counts(entry, active, len(loader), wide.VALIDATION_IMAGES)
    actual = list(map(float, raw['coco_eval_bbox']))
    expected = [reference['metrics'][name] for name in wide.archive.METRIC_NAMES]
    comparison = wide.archive.compare_metrics(actual, expected)
    exact = comparison['max_abs_diff'] == 0
    return dict(**comparison, exact=exact, accepted=exact and restored(),
                images=wide.VALIDATION_IMAGES, batch_size=wide.EVAL_BATCH_SIZE, execution=execution)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--reference-accuracy', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    if output.exists() or int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('Expected one GPU process and an unused report path')
    base = wide.archive.read_spec(args.model_spec)
    if Path(base['source']) != ROOT:
        raise ValueError('Execute the runner from its frozen source')
    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if (checkpoint.get('arm'), checkpoint.get('seed'), checkpoint.get('completed_epochs')) != ('wide', 0, 1):
        raise ValueError('Expected the retained seed-0 epoch-1 wide raw checkpoint')
    spec = paired_model_spec(base, checkpoint_path, checkpoint)
    del checkpoint
    reference_file = Path(args.reference_accuracy).resolve()
    reference = json.loads(reference_file.read_text())
    if (reference.get('passed') is not True or reference.get('evidence') != 'wide'
            or Path(reference['model_spec']['checkpoint']).resolve() != checkpoint_path):
        raise ValueError('Expected the successful wide acceptance report on the same raw checkpoint')
    entry = wide.stage1.benchmark_entry()
    model, postprocessor, loaded = wide.stage1.prepare(entry, spec)
    model.float().requires_grad_(False)
    _, loader = wide.validation_loader(spec, batch_size=1, workers=0)
    inputs = [(images.cuda(), targets[0]['orig_size'][None].cuda(), int(targets[0]['image_id']))
              for images, targets in itertools.islice(loader, 4)]
    if len(inputs) != 4:
        raise RuntimeError('Expected four native validation inputs')
    before_state, before_methods = wide.state_stamp(model), methods_stamp(model)

    def restored():
        return wide.state_stamp(model) == before_state and methods_stamp(model) == before_methods

    result = dict(passed=False, validated_speed_gain=False, checkpoint=str(checkpoint_path), loaded=loaded,
        step_px=STEP_PX, wide_chunk_size=CHUNK_SIZE, reference_accuracy=str(reference_file),
        precision='fp32', environment=wide.stage1.environment())
    result['probe'] = run_probe(entry, model, spec, inputs, restored)
    print('Four native inputs exactly matched boxes, logits and pre-gate evidence.', flush=True)
    image, sizes, image_id = inputs[0]
    result['scalar_sync'] = count_scalar_sync(entry, model, spec, image)
    if not restored():
        raise RuntimeError('Scalar-sync instrumentation did not restore methods/state')
    result['benchmark'] = run_benchmark(entry, model, postprocessor, spec, image, sizes, restored)
    result['benchmark']['image_id'] = image_id
    improvement = result['benchmark']['latency_reduction_pct']
    print(json.dumps(dict(latency_reduction_pct=improvement, threshold_pct=SAVE_THRESHOLD_PCT)), flush=True)
    if improvement > SAVE_THRESHOLD_PCT:
        result['status'] = 'awaiting_accuracy'
        wide.archive.write_json(output, result)
        result['accuracy'] = run_accuracy(entry, model, postprocessor, spec, reference, restored)
        result['passed'] = result['accuracy']['accepted']
        result['validated_speed_gain'] = result['passed']
        result['status'] = 'validated' if result['passed'] else 'accuracy_mismatch'
    else:
        result.update(passed=True, status='below_latency_threshold')
    result['state_and_methods_restored'] = restored()
    wide.archive.write_json(output, result)
    print(json.dumps(dict(status=result['status'], passed=result['passed'], output=str(output))), flush=True)
    if not result['passed']:
        raise RuntimeError('Cached accuracy did not exactly reproduce the twelve accepted metrics')


if __name__ == '__main__':
    main()
