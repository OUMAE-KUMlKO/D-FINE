#!/usr/bin/env python3
"""Final same-process comparison of already validated G5 inference paths."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--validation', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError('Refusing to replace a benchmark')
    source = json.loads(Path(args.model_spec).read_text())['source']
    sys.path.insert(0, source)
    from tools import evaluate_g5_fixed_geometry_cache as verified
    from tools.evaluate_g5_wide_adaptation import paired_model_spec
    wide = verified.wide
    base = wide.archive.read_spec(args.model_spec)
    checkpoint_path = Path(args.checkpoint).resolve()
    validation = json.loads(Path(args.validation).read_text())
    if (validation.get('status') != 'validated' or not validation['accuracy']['exact']
            or Path(validation['checkpoint']).resolve() != checkpoint_path):
        raise ValueError('Expected the exact validated combined path on these raw weights')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    spec = paired_model_spec(base, checkpoint_path, checkpoint)
    del checkpoint
    entry = wide.stage1.benchmark_entry()
    model, postprocessor, loaded = wide.stage1.prepare(entry, spec)
    model.float().requires_grad_(False)
    _, loader = wide.validation_loader(spec, batch_size=1, workers=0)
    images, targets = next(iter(loader))
    images, sizes = images.cuda(), targets[0]['orig_size'][None].cuda()
    before = wide.state_stamp(model), verified.methods_stamp(model)
    forwards = 1 + wide.WARMUP + wide.ITERATIONS * wide.REPEATS
    cases = {}
    order = (('wide_begin', False, False), ('scalar_begin', True, False),
             ('combined', True, True), ('scalar_end', True, False), ('wide_end', False, False))
    for name, scalar_enabled, combined in order:
        with ExitStack() as stack:
            evidence = stack.enter_context(wide.experiment_context(
                entry, model, spec, 2., 128, collect_stats=False))
            scalar = stack.enter_context(verified.G5ScalarValidationCache(model)) if scalar_enabled else None
            decode = stack.enter_context(verified.G5DecodeReuse(model)) if combined else None
            geometry = stack.enter_context(verified.G5FixedGeometryCache(
                model, allow_fixed_inference_reference=True)) if combined else None
            timing = entry.time_precision(model, postprocessor, images, sizes, 'fp32',
                                          wide.WARMUP, wide.ITERATIONS, wide.REPEATS)
        if scalar_enabled:
            execution = verified.validated_counts(entry, (evidence, scalar, decode, geometry),
                                                  forwards, forwards)
        else:
            execution = wide.execution_report(entry, evidence, forwards, forwards, 128)
        restored = (wide.state_stamp(model), verified.methods_stamp(model)) == before
        if not restored or not timing['finite_outputs']:
            raise RuntimeError(f'Failed state/output checks for {name}')
        cases[name] = dict(**timing, execution=execution, state_and_methods_restored=restored)
        print(json.dumps(dict(case=name, mean_ms=timing['forward_and_postprocess']['mean_ms'])), flush=True)
    means = {name: row['forward_and_postprocess']['mean_ms'] for name, row in cases.items()}
    comparisons = {}
    for reference in ('wide', 'scalar'):
        best = min((reference + '_begin', reference + '_end'), key=means.get)
        comparisons[reference] = dict(conservative_reference=best,
            reduction_ms=means[best] - means['combined'],
            reduction_pct=100 * (means[best] - means['combined']) / means[best])
    report = dict(passed=True, loaded=loaded, checkpoint=str(checkpoint_path), source=source,
        validation=str(Path(args.validation).resolve()), environment=wide.stage1.environment(),
        image_id=int(targets[0]['image_id'].item()), orig_size_wh=sizes.cpu().tolist(),
        precision='fp32', input='first native validation image GPU resident 640x640 batch1',
        scope='forward + native GPU postprocessor; no read/decode/CPU preprocessing/H2D',
        profiler_used=False, warmup=wide.WARMUP, iterations=wide.ITERATIONS, repeats=wide.REPEATS,
        order=[row[0] for row in order], cases=cases, mean_ms=means, comparisons=comparisons,
        metric_points=validation['accuracy']['points'])
    wide.archive.write_json(output, report)
    print(json.dumps(dict(passed=True, output=str(output), mean_ms=means, comparisons=comparisons)), flush=True)


if __name__ == '__main__':
    main()
