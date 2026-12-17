#!/usr/bin/env python3
"""Measure backbone Conv-BN deployment fusion on the compiled G5-tail variant."""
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
from tools.g5_backbone_deploy_fusion import G5BackboneDeployFusion
from tools.evaluate_g5_core_tail_fusion import counts as tail_counts

fixed, wide = ordered.fixed, ordered.wide
def counts(entry, active, forwards, images):
    result = tail_counts(entry, active, forwards, images)
    backbone = result['extras'].get('backbone')
    if backbone is not None and backbone['converted_count'] <= 0:
        raise RuntimeError('Backbone deployment conversion did not execute')
    return result


@contextmanager
def contexts(entry, model, spec, args, case):
    from tools.g5_conv_deploy_fusion import G5ConvDeployFusion
    with ExitStack() as stack:
        extras = {}
        if case != 'baseline':
            extras['tail'] = stack.enter_context(G5CoreTailFusion(model, compile_core=True))
        base = stack.enter_context(fixed.contexts(entry, model, spec, True))
        extras['conv'] = stack.enter_context(G5ConvDeployFusion(model))
        if case == 'combined':
            extras['backbone'] = stack.enter_context(G5BackboneDeployFusion(model))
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
    parser.add_argument('--case', choices=('baseline', 'compiled', 'combined'), default='baseline')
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
        raise ValueError('Expected validated compiled-tail reference on the same raw weights')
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
        output_evidence_dim=64, adaptation_steps=0, checkpoint=str(checkpoint), component='model',
        source=str(ROOT), loaded=loaded, environment=wide.stage1.environment(),
        baseline='23924 compiled full G5 tail plus 23918 encoder conv; original wide encoder64',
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
            baseline, baseline_execution = ordered.probe(entry, model, spec, args, 'compiled', inputs)
            result['baseline_execution'] = baseline_execution
            result['probes'] = {}
            snapshots, execution = ordered.probe(entry, model, spec, args, 'combined', inputs)
            differences = []
            for old, new in zip(baseline, snapshots):
                if new['shared_evidence'].shape != (300, 4, 33, 64):
                    raise RuntimeError('Backbone fusion must keep the 64D shared interface')
                differences.append({name: wide.tensor_difference(old[name], value,
                    feature=name == 'shared_evidence') for name, value in new.items()})
            if not restored():
                raise RuntimeError('Backbone fusion failed to restore model state')
            result['probes']['combined'] = dict(differences=differences, execution=execution)
            print(json.dumps(dict(case='combined', passed=True,
                evidence_relative_rmse=[d['shared_evidence']['relative_rmse'] for d in differences])), flush=True)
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
