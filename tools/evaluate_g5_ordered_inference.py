#!/usr/bin/env python3
"""Independent, ordered G5 inference experiments on the retained raw weights."""
import argparse
from contextlib import contextmanager, ExitStack
import itertools
import json
from pathlib import Path
import sys
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import evaluate_g5_fixed_geometry_cache as fixed
from tools.evaluate_g5_decode_reuse import capture_layer_outputs
from tools.evaluate_g5_wide_adaptation import paired_model_spec

wide = fixed.wide


@contextmanager
def contexts(entry, model, spec, args, case):
    with ExitStack() as stack:
        base = stack.enter_context(fixed.contexts(entry, model, spec, True))
        extras = {}
        if args.baseline_probability or case == 'probability':
            from tools.g5_unused_probability import G5UnusedProbability
            extras['probability'] = stack.enter_context(G5UnusedProbability(model))
        if args.baseline_streamline or case == 'streamline':
            from tools.g5_compact_band_geometry import G5CompactBandGeometry
            extras['streamline'] = stack.enter_context(G5CompactBandGeometry(model))
        if case in ('conv', 'combined'):
            from tools.g5_conv_deploy_fusion import G5ConvDeployFusion
            extras['conv'] = stack.enter_context(G5ConvDeployFusion(model))
        if case in ('local', 'combined'):
            from tools.g5_local_tensor_fusion import G5LocalTensorFusion
            extras['local'] = stack.enter_context(G5LocalTensorFusion(model))
        yield base, extras


def counts(entry, active, forwards, images):
    base, extras = active
    result = fixed.validated_counts(entry, base, forwards, images)
    result['extras'] = {name: value.report() for name, value in extras.items()}
    if 'streamline' in extras:
        expected = dict(calls=forwards, compact_calls=forwards, bypasses=0)
        if result['extras']['streamline'] != expected:
            raise RuntimeError('Compact geometry must execute once per model forward')
    if 'conv' in extras and result['extras']['conv']['converted_count'] <= 0:
        raise RuntimeError('No encoder convolution was converted')
    if 'local' in extras:
        for row in result['extras']['local']['helpers'].values():
            if row != dict(compiled_calls=6 * forwards, bypasses=0):
                raise RuntimeError('Local fusion must compile both helpers in every G5 head')
    return result


def probe(entry, model, spec, args, case, inputs):
    snapshots = []
    with contexts(entry, model, spec, args, case) as active:
        for images, sizes, image_id in inputs:
            with (capture_layer_outputs(model) as (layers, decodes),
                  wide.capture_evidence(model) as evidence,
                  torch.inference_mode(), torch.autocast('cuda', enabled=False)):
                outputs = model(images)
            entry.validate_predictions(outputs)
            if len(evidence) != 6 or any(value is not evidence[0] for value in evidence):
                raise RuntimeError('Six heads must reuse one pre-gate evidence tensor')
            if len(decodes) != 12:
                raise RuntimeError('Expected twelve native pre/post decoder boxes')
            snapshot = {name: outputs[name].detach().cpu() for name in wide.PREDICTIONS}
            snapshot.update(layers)
            snapshot['shared_evidence'] = evidence[0].detach().cpu()
            snapshots.append(snapshot)
        execution = counts(entry, active, len(inputs), len(inputs))
    return snapshots, execution


def benchmark(entry, model, postprocessor, spec, args, case, inputs):
    results, samples = [], []
    with contexts(entry, model, spec, args, case) as active:
        for images, sizes, image_id in inputs:
            value = entry.time_precision(model, postprocessor, images, sizes, 'fp32',
                                         30, args.iterations, 3)
            samples.extend(value['forward_and_postprocess_samples_ms'])
            results.append(dict(image_id=image_id, **value))
            print(json.dumps(dict(case=case, image_id=image_id,
                                  mean_ms=value['forward_and_postprocess']['mean_ms'])), flush=True)
        forwards = len(inputs) * (1 + 30 + 3 * args.iterations)
        execution = counts(entry, active, forwards, forwards)
    return dict(per_image=results, aggregate=entry.summarize_ms(samples), execution=execution,
                warmup_per_image=30, iterations=args.iterations, repeats=3)


def accuracy(entry, model, postprocessor, spec, args, case, expected):
    from src.solver.det_engine import evaluate
    cfg, loader = wide.validation_loader(spec, batch_size=4, workers=4)
    device = torch.device('cuda:0')
    with contexts(entry, model, spec, args, case) as active:
        with torch.inference_mode(), torch.autocast('cuda', enabled=False):
            metrics, _ = evaluate(model, cfg.criterion.to(device).eval(), postprocessor,
                loader, cfg.evaluator, device,
                epoch=spec['expected_checkpoint_metadata']['data_epoch'], use_wandb=False)
        execution = counts(entry, active, len(loader), len(loader.dataset))
    actual = list(map(float, metrics['coco_eval_bbox']))
    deltas = [100 * (a - b) for a, b in zip(actual, expected)]
    exact = actual == expected
    accepted = exact if args.experiment != 'fusion' else all(deltas[i] >= -.01 for i in (0, 2, 3))
    return dict(metrics=actual, expected_metrics=expected, delta_points=deltas,
                metric_points=dict(zip(wide.archive.METRIC_NAMES, [100*x for x in actual])),
                exact=exact, accepted=accepted, images=548, batch_size=4, execution=execution)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--reference-validation', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--experiment', choices=('probability', 'streamline', 'fusion'), required=True)
    parser.add_argument('--baseline-probability', action='store_true')
    parser.add_argument('--baseline-streamline', action='store_true')
    parser.add_argument('--iterations', type=int, default=50)
    parser.add_argument('--benchmark-only', choices=('baseline', 'conv', 'local', 'combined'))
    parser.add_argument('--accuracy-only', choices=('conv', 'local', 'combined'))
    args = parser.parse_args()
    path = Path(args.output).resolve()
    if path.exists() or args.iterations <= 0:
        raise ValueError('Expected a new report path and positive iterations')
    source = wide.archive.read_spec(args.model_spec)
    if Path(source['source']).resolve() != ROOT:
        raise ValueError('Execute from the frozen source')
    checkpoint = Path(args.checkpoint).resolve()
    raw = torch.load(checkpoint, map_location='cpu', weights_only=False)
    spec = paired_model_spec(source, checkpoint, raw)
    del raw
    reference = json.loads(Path(args.reference_validation).read_text())
    if not reference['passed'] or Path(reference['checkpoint']).resolve() != checkpoint:
        raise ValueError('Expected validated results for these exact raw weights')
    expected = reference['accuracy']['metrics']
    entry = wide.stage1.benchmark_entry()
    model, postprocessor, loaded = wide.stage1.prepare(entry, spec)
    model.eval().float().requires_grad_(False)
    _, loader = wide.validation_loader(spec, batch_size=1, workers=0)
    inputs = [(x.cuda(), y[0]['orig_size'][None].cuda(), int(y[0]['image_id']))
              for x, y in itertools.islice(loader, 4)]
    from tools import g5_wide_band
    if args.experiment == 'fusion':
        from tools.g5_local_tensor_fusion import restoration_stamp as local_stamp
    else:
        local_stamp = lambda model: None
    def stamp():
        attributes = tuple(('_omit_geometry_probabilities' in vars(head),
                            vars(head).get('_omit_geometry_probabilities'))
                           for head in model.refiner.heads)
        return (wide.state_stamp(model), fixed.methods_stamp(model),
                g5_wide_band._band_geometry, attributes, local_stamp(model))
    before = stamp()
    def restored():
        return stamp() == before
    candidates = ['conv', 'local', 'combined'] if args.experiment == 'fusion' else [args.experiment]
    result = dict(passed=False, experiment=args.experiment, checkpoint=str(checkpoint),
        component='model', loaded=loaded, source=str(ROOT), environment=wide.stage1.environment(),
        baseline_probability=args.baseline_probability, baseline_streamline=args.baseline_streamline,
        protocol='FP32/noTF32, four fixed native images, GPU resident640 batch1, forward+GPU postprocess',
        image_ids=[row[2] for row in inputs], profiler_used=False, probes={}, cases={}, errors={})
    if args.accuracy_only:
        result['accuracy'] = accuracy(entry, model, postprocessor, spec, args,
                                      args.accuracy_only, expected)
        result.update(selected=args.accuracy_only, passed=result['accuracy']['accepted'] and restored(),
                      state_and_methods_restored=restored())
        result['status'] = 'validated' if result['passed'] else 'accuracy_mismatch'
        wide.archive.write_json(path, result)
        print(json.dumps(dict(status=result['status'], selected=result['selected'],
                              metric_points=result['accuracy']['metric_points'])), flush=True)
        return
    if args.benchmark_only:
        case = args.benchmark_only
        result['cases'][case] = benchmark(entry, model, postprocessor, spec, args, case, inputs)
        result.update(passed=restored(), status='benchmark_only', state_and_methods_restored=restored())
        wide.archive.write_json(path, result)
        if not result['passed']:
            raise RuntimeError('Isolated benchmark failed state restoration')
        print(json.dumps(dict(case=case, aggregate=result['cases'][case]['aggregate'])), flush=True)
        return
    reference_snapshots, _ = probe(entry, model, spec, args, 'baseline', inputs)
    eligible = []
    for case in candidates:
        if case == 'combined' and 'local' in result['errors']:
            result['errors'][case] = 'Skipped because standalone local compilation failed'
            continue
        try:
            candidate, execution = probe(entry, model, spec, args, case, inputs)
            differences = [{name: wide.tensor_difference(old[name], value,
                atol=1e-4 if name == 'pred_boxes' else 1e-3)
                for name, value in new.items()} for old, new in zip(reference_snapshots, candidate)]
            if args.experiment == 'fusion':
                matched = all(row[name]['close'] for row in differences for name in wide.PREDICTIONS)
            else:
                matched = all(info['exact'] for row in differences for info in row.values())
            result['probes'][case] = dict(passed=matched, differences=differences, execution=execution)
            if matched:
                eligible.append(case)
            print(json.dumps(dict(probe_case=case, passed=matched)), flush=True)
        except Exception:
            result['errors'][case] = traceback.format_exc()
            print(result['errors'][case], flush=True)
        if not restored():
            raise RuntimeError('Probe failed to restore original model')
    wide.archive.write_json(path, result)
    for case in ['baseline_begin', *eligible, 'baseline_end']:
        mode = 'baseline' if case.startswith('baseline') else case
        result['cases'][case] = benchmark(entry, model, postprocessor, spec, args, mode, inputs)
        if not restored():
            raise RuntimeError('Benchmark failed to restore original model')
        wide.archive.write_json(path, result)
    means = {name: value['aggregate']['mean_ms'] for name, value in result['cases'].items()}
    baseline = min(('baseline_begin', 'baseline_end'), key=means.get)
    gains = {name: 100 * (means[baseline] - means[name]) / means[baseline] for name in eligible}
    result.update(mean_ms=means, conservative_baseline=baseline, reduction_pct=gains)
    selected = min(eligible, key=means.get) if eligible else None
    result['selected'] = selected if selected and gains[selected] > .5 else None
    if result['selected']:
        result['status'] = 'awaiting_accuracy'
        wide.archive.write_json(path, result)
        result['accuracy'] = accuracy(entry, model, postprocessor, spec, args, selected, expected)
        result['passed'] = result['accuracy']['accepted'] and restored()
        result['status'] = 'validated' if result['passed'] else 'accuracy_mismatch'
    else:
        result.update(passed=bool(eligible), status='no_retained_speed_gain')
    result['state_and_methods_restored'] = restored()
    wide.archive.write_json(path, result)
    print(json.dumps({key: result[key] for key in ('status', 'selected', 'mean_ms', 'reduction_pct', 'passed')}), flush=True)


if __name__ == '__main__':
    main()
