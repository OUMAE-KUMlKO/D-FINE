#!/usr/bin/env python3
"""Measure fusion of the complete post-sampling G5 scoring and decode tensor tail."""
import argparse
from contextlib import contextmanager, ExitStack
import itertools
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import evaluate_g5_ordered_inference as ordered
from tools.g5_core_tail_fusion import G5CoreTailFusion

fixed, wide = ordered.fixed, ordered.wide
def validate_native_cache(report, forwards):
    if (report['mode'] != 'shared_evidence' or report['forwards'] != forwards
            or len(report['layers']) != 6):
        raise RuntimeError('Expected six shared G5 layers')
    for index, row in enumerate(report['layers']):
        first = forwards if index == 0 else 0
        later = forwards - first
        expected = dict(head_calls=forwards, query_projection_calls=0, score_head_calls=0,
            grid_builds=first, grid_cache_hits=later, projection_calls=first,
            projection_skips=later, encode_calls=first, evidence_cache_hits=later)
        for name in ('grid_sample_calls', 'strip_encoder_calls', 'edge_fusion_calls'):
            if index == 0:
                if row[name] < forwards:
                    raise RuntimeError('Missing first-layer image evidence encoding')
            else:
                expected[name] = 0
        if any(row[name] != value for name, value in expected.items()):
            raise RuntimeError(f'Unexpected native G5 calls: {row}')


def counts(entry, active, forwards, images):
    base, extras = active
    if 'tail' not in extras:
        result = fixed.validated_counts(entry, base, forwards, images)
    else:
        evidence, scalar, decode, geometry = base
        original_validator = wide.validate_cache
        try:
            wide.validate_cache = validate_native_cache
            result = wide.execution_report(entry, evidence, forwards, images, 128)
        finally:
            wide.validate_cache = original_validator
        expected_cache = dict(calls=6*forwards, builds=forwards, cache_hits=5*forwards, bypasses=0)
        actual = scalar.report()
        if actual != dict(forwards=forwards, scalar_valid=expected_cache):
            raise RuntimeError(f'Unexpected scalar counters: {actual}')
        result['scalar_validation_cache'] = actual
        actual = geometry.report()
        if actual != dict(forwards=forwards, reference_valid=expected_cache, candidate_positions=expected_cache):
            raise RuntimeError(f'Unexpected geometry counters: {actual}')
        result['fixed_geometry_cache'] = actual
        actual = decode.report()
        expected_decode = dict(pre_decodes=forwards, head_decodes=0, post_decodes_skipped=forwards, bypasses=0)
        if actual != dict(forwards=forwards, layers=[expected_decode]*6):
            raise RuntimeError(f'Unexpected native decode counters: {actual}')
        result['decode_reuse'] = actual
        tail = extras['tail'].report()
        expected_tail = dict(core_calls=forwards, fused_query_projection=forwards,
            fused_score_head=forwards, fused_head_decode=forwards, bypasses=0)
        if len(tail['layers']) != 6 or any(row != expected_tail for row in tail['layers']):
            raise RuntimeError(f'Unexpected fused logical operations: {tail}')
    result['extras'] = {name: obj.report() for name, obj in extras.items()}
    if result['extras']['conv']['converted_count'] <= 0:
        raise RuntimeError('Convolution deployment conversion did not execute')
    return result


@contextmanager
def contexts(entry, model, spec, args, case):
    from tools.g5_conv_deploy_fusion import G5ConvDeployFusion
    with ExitStack() as stack:
        extras = {}
        if case in ('eager', 'compiled'):
            extras['tail'] = stack.enter_context(G5CoreTailFusion(model, compile_core=case == 'compiled'))
        base = stack.enter_context(fixed.contexts(entry, model, spec, True))
        extras['conv'] = stack.enter_context(G5ConvDeployFusion(model))
        yield base, extras


def run_accuracy(entry, model, postprocessor, spec, args, expected):
    from src.solver.det_engine import evaluate
    cfg, loader = wide.validation_loader(spec, batch_size=4, workers=4)
    device = torch.device('cuda:0')
    with contexts(entry, model, spec, args, args.case) as active:
        with torch.inference_mode(), torch.autocast('cuda', enabled=False):
            raw, _ = evaluate(model, cfg.criterion.to(device).eval(), postprocessor,
                loader, cfg.evaluator, device,
                epoch=spec['expected_checkpoint_metadata']['data_epoch'], use_wandb=False)
        execution = ordered.counts(entry, active, len(loader), len(loader.dataset))
    actual = list(map(float, raw['coco_eval_bbox']))
    return dict(metrics=actual, expected_metrics=expected,
                metric_points=dict(zip(wide.archive.METRIC_NAMES, [100*x for x in actual])),
                delta_points=[100*(a-b) for a, b in zip(actual, expected)],
                images=548, batch_size=4, execution=execution, adaptation_steps=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--reference-validation', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--phase', choices=('probe', 'benchmark', 'accuracy'), required=True)
    parser.add_argument('--case', choices=('baseline', 'compiled'), default='baseline')
    parser.add_argument('--iterations', type=int, default=50)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError('Do not overwrite experiment results')
    base = wide.archive.read_spec(args.model_spec)
    if Path(base['source']).resolve() != ROOT:
        raise ValueError('Run from the frozen source')
    checkpoint = Path(args.checkpoint).resolve()
    raw = torch.load(checkpoint, map_location='cpu', weights_only=False)
    spec = ordered.paired_model_spec(base, checkpoint, raw)
    del raw
    reference = json.loads(Path(args.reference_validation).read_text())
    if not reference['passed'] or Path(reference['checkpoint']).resolve() != checkpoint:
        raise ValueError('Expected accepted conv-only reference on the same raw weights')
    entry = wide.stage1.benchmark_entry()
    model, postprocessor, loaded = wide.stage1.prepare(entry, spec)
    model.eval().float().requires_grad_(False)
    def stamp():
        return (wide.state_stamp(model), fixed.methods_stamp(model),
                tuple(head.forward for head in model.refiner.heads))
    before = stamp()
    def restored():
        return stamp() == before
    result = dict(passed=False, phase=args.phase, case=args.case,
        output_evidence_dim=64, adaptation_steps=0, compile_mode='fullgraph_dynamic_default', checkpoint=str(checkpoint), component='model',
        source=str(ROOT), loaded=loaded, environment=wide.stage1.environment(),
        baseline='23918 conv-only deployment; all prior retained G5 caches; probability/compact/local OFF',
        reference_validation=str(Path(args.reference_validation).resolve()),
        protocol='4 native fixed images640 batch1 FP32/noTF32;30warmup+3x50/image;forward+GPUpostprocess')
    # Reuse the tested timing/capture harness with this experiment's explicit context order.
    ordered.contexts = contexts
    ordered.counts = counts
    if args.phase == 'accuracy':
        result['accuracy'] = run_accuracy(entry, model, postprocessor, spec, args,
                                          reference['accuracy']['metrics'])
    else:
        _, loader = wide.validation_loader(spec, batch_size=1, workers=0)
        inputs = [(x.cuda(), y[0]['orig_size'][None].cuda(), int(y[0]['image_id']))
                  for x, y in itertools.islice(loader, 4)]
        result['image_ids'] = [row[2] for row in inputs]
        if args.phase == 'benchmark':
            result['benchmark'] = ordered.benchmark(entry, model, postprocessor,
                                                    spec, args, args.case, inputs)
        else:
            baseline, baseline_execution = ordered.probe(entry, model, spec, args, 'baseline', inputs)
            result['baseline_execution'] = baseline_execution
            result['probes'] = {}
            for case in ('eager', 'compiled'):
                snapshots, execution = ordered.probe(entry, model, spec, args, case, inputs)
                differences = []
                for old, new in zip(baseline, snapshots):
                    if not torch.equal(old['shared_evidence'], new['shared_evidence']):
                        raise RuntimeError('Tail fusion must not change shared image evidence')
                    compared = {name: wide.tensor_difference(old[name], value,
                        feature=name == 'shared_evidence', atol=1e-4) for name, value in new.items()}
                    if case == 'eager' and not all(row['close'] for row in compared.values()):
                        raise RuntimeError('Eager fused-core formulas differ from the native head')
                    differences.append(compared)
                if not restored():
                    raise RuntimeError('Tail fusion failed to restore model state')
                result['probes'][case] = dict(differences=differences, execution=execution)
                print(json.dumps(dict(case=case, passed=True,
                    max_abs=max(d['max_abs'] for im in differences for d in im.values()))), flush=True)
    result['state_and_methods_restored'] = restored()
    result['passed'] = restored()
    if not result['passed']:
        raise RuntimeError('Final model restoration failed')
    wide.archive.write_json(output, result)
    summary = dict(phase=args.phase, case=args.case, passed=True, output=str(output))
    if args.phase == 'accuracy':
        summary.update(metric_points=result['accuracy']['metric_points'], delta_points=result['accuracy']['delta_points'])
    elif args.phase == 'benchmark':
        summary['aggregate'] = result['benchmark']['aggregate']
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
