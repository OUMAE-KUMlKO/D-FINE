#!/usr/bin/env python3
"""Compare wide-band FP32 predictions on the same four native validation images."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import evaluate_shared_g5_archive as archive
from tools import profile_shared_g5_inference as stage1
from tools.evaluate_g5_wide_band import tensor_difference, validation_loader
from tools.g5_cache_diagnostic import G5CacheDiagnostic
from tools.g5_wide_band import WideBandEvidence
from tools.validate_shared_g5_fastpath import fastpath_context

CONTEXTS = {
    'no_grad_off': (torch.no_grad, 'baseline'),
    'no_grad_both': (torch.no_grad, 'both'),
    'inference_off': (torch.inference_mode, 'baseline'),
    'inference_both': (torch.inference_mode, 'both'),
}
BACKEND_FLAGS = {
    'tf32_matmul': (torch.backends.cuda.matmul, 'allow_tf32'),
    'tf32_cudnn': (torch.backends.cudnn, 'allow_tf32'),
    'cudnn_benchmark': (torch.backends.cudnn, 'benchmark'),
    'cudnn_deterministic': (torch.backends.cudnn, 'deterministic'),
}


def backend_flags():
    return {name: getattr(owner, attr) for name, (owner, attr) in BACKEND_FLAGS.items()}


def apply_backend_flags(flags):
    for name, (owner, attr) in BACKEND_FLAGS.items():
        setattr(owner, attr, flags[name])


@contextmanager
def capture_first_encoding(model):
    module = sys.modules[type(model.refiner.heads[0]).__module__]
    original = module.encode_distribution_candidates
    captured = {}

    def encode(*args, **kwargs):
        evidence = original(*args, **kwargs)
        if not captured:
            grid, valid = args[1:3]
            captured.update(input_grid=grid.detach().cpu(), point_valid=valid.detach().cpu(),
                            pre_gate_evidence=evidence.detach().cpu())
        return evidence

    module.encode_distribution_candidates = encode
    try:
        yield captured
    finally:
        module.encode_distribution_candidates = original


def run_case(model, images, gradient_context, fastpath_mode):
    with (WideBandEvidence(model, 2., wide_chunk_size=128, collect_stats=False) as wide,
          G5CacheDiagnostic(model, 'shared_evidence') as cache,
          fastpath_context(model, fastpath_mode) as fastpath,
          capture_first_encoding(model) as captured,
          gradient_context(), torch.autocast('cuda', enabled=False)):
        output = model(images)
    count = images.shape[0] * 300
    if (captured['pre_gate_evidence'].shape != (count, 4, 33, 64)
            or output['pred_boxes'].shape != (images.shape[0], 300, 4)
            or output['pred_logits'].shape != (images.shape[0], 300, 10)
            or wide.report()['encode_calls'] != 1 or cache.report()['layers'][0]['encode_calls'] != 1):
        raise RuntimeError('Unexpected first G5 encoding or prediction shape')
    for name in ('pred_boxes', 'pred_logits'):
        captured[name] = output[name].detach().cpu()
    return captured, dict(wide=wide.report(), fastpath=fastpath.report() if fastpath else None)


def compare(reference, candidate):
    return {
        name: (dict(exact=torch.equal(reference[name], value),
                    changed=int(torch.count_nonzero(reference[name] != value)))
               if name == 'point_valid' else
               tensor_difference(reference[name], value, feature=name == 'pre_gate_evidence'))
        for name, value in candidate.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--config', help='Optional native config override in the diagnostic source')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError('Refusing to replace an existing diagnostic')
    spec = archive.read_spec(args.model_spec)
    # Preserve the checkpoint and strict archive contract when using a fresh source snapshot.
    spec['source'] = str(ROOT)
    if args.config:
        spec['config'] = str(Path(args.config).resolve())
    profiles = {'trainer': backend_flags()}
    model, _, loaded = stage1.prepare(stage1.benchmark_entry(), spec)
    model.float().requires_grad_(False)
    profiles['wide_reference'] = backend_flags()
    _, loader = validation_loader(spec, batch_size=4, workers=0)
    images, targets = next(iter(loader))
    if images.shape != (4, 3, 640, 640):
        raise ValueError('Expected the first four native 640x640 validation images')
    images = images.cuda()
    snapshots, executions, comparisons = {}, {}, {}
    for profile, flags in profiles.items():
        apply_backend_flags(flags)
        for name, (gradient_context, fastpath_mode) in CONTEXTS.items():
            case = f'{profile}/{name}'
            snapshots[case], executions[case] = run_case(model, images, gradient_context, fastpath_mode)
            print(f'Captured {case}', flush=True)
        for left, right in (('no_grad_off', 'no_grad_both'), ('inference_off', 'inference_both'),
                            ('no_grad_off', 'inference_off'), ('no_grad_both', 'inference_both')):
            comparisons[f'{profile}/{left} -> {profile}/{right}'] = compare(
                snapshots[f'{profile}/{left}'], snapshots[f'{profile}/{right}'])
    for name in CONTEXTS:
        comparisons[f'trainer/{name} -> wide_reference/{name}'] = compare(
            snapshots[f'trainer/{name}'], snapshots[f'wide_reference/{name}'])
    archive.write_json(output, dict(image_ids=[int(target['image_id']) for target in targets],
        step_px=2., wide_chunk_size=128, requires_grad=False, backend_profiles=profiles, loaded=loaded,
        model_spec=spec, environment=stage1.environment(), comparisons=comparisons, execution=executions))
    print(json.dumps({'output': str(output), 'max_abs': {
        label: {name: row.get('max_abs', row.get('changed')) for name, row in comparison.items()}
        for label, comparison in comparisons.items()
    }}, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
