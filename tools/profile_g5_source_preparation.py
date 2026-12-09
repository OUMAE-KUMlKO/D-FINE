#!/usr/bin/env python3
"""Profile only G5 feature-map preparation with the retained wide-band weights."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import evaluate_g5_wide_band as wide
from tools.evaluate_g5_wide_adaptation import paired_model_spec


PREFIX = 'g5/source_preparation'
WARMUP, PROFILED = 2, 4
OPERATIONS = ('float', 'isfinite_validity', 'flatten', 'all',
              'isfinite_sanitize', 'zeros_like', 'where')


@contextmanager
def source_ranges(model):
    active = None
    sources = []
    restores = []

    def replace(owner, name, value):
        restores.append((owner, name, name in vars(owner), vars(owner).get(name)))
        setattr(owner, name, value)

    def wrap_operation(original, name):
        def wrapped(*args, **kwargs):
            if active is None or not args:
                return original(*args, **kwargs)
            tensor = args[0]
            label = None
            if name == 'float' and tensor.shape == active.shape:
                label = 'float'
            elif name == 'isfinite' and tensor is active.source:
                label = 'isfinite_validity' if active.mask is None else 'isfinite_sanitize'
            elif name == 'flatten' and tensor is active.mask:
                label = 'flatten'
            elif name == 'all' and tensor is active.flattened:
                label = 'all'
            elif name == 'zeros_like' and tensor is active.source:
                label = 'zeros_like'
            elif name == 'where' and len(args) == 3 and args[1] is active.source and tensor is active.mask:
                label = 'where'
            if label is None:
                return original(*args, **kwargs)
            with torch.profiler.record_function(f'{PREFIX}/layer{active.layer}/{label}'):
                result = original(*args, **kwargs)
            if name == 'float':
                active.source = result
            elif name == 'isfinite':
                active.mask = result
            elif name == 'flatten':
                active.flattened = result
            return result
        return wrapped

    def wrap_head(original, layer):
        def forward(feature_map, *args, **kwargs):
            nonlocal active
            if layer == 0:
                sources.append([])
            sources[-1].append((feature_map.data_ptr(), tuple(feature_map.shape),
                                feature_map.stride(), str(feature_map.dtype)))
            previous = active
            active = SimpleNamespace(layer=layer, shape=feature_map.shape, source=None, mask=None, flattened=None)
            try:
                return original(feature_map, *args, **kwargs)
            finally:
                active = previous
        return forward

    try:
        for owner, names in ((torch.Tensor, ('float', 'flatten', 'all')),
                             (torch, ('isfinite', 'zeros_like', 'where'))):
            for name in names:
                replace(owner, name, wrap_operation(getattr(owner, name), name))
        for layer, head in enumerate(model.refiner.heads):
            replace(head, 'forward', wrap_head(head.forward, layer))
        yield sources
    finally:
        for owner, name, existed, original in reversed(restores):
            if existed:
                setattr(owner, name, original)
            else:
                delattr(owner, name)


def source_report(profile, sources):
    if not sources or any(len(forward) != 6 or any(row != forward[0] for row in forward) for forward in sources):
        raise RuntimeError('Expected the same source tensor layout and storage at all six heads per forward')
    events = {event.key: event for event in profile.key_averages() if event.key.startswith(PREFIX + '/')}
    layers = []
    for layer in range(6):
        operations = {}
        for name in OPERATIONS:
            event = events.get(f'{PREFIX}/layer{layer}/{name}')
            if event is None or event.count != len(sources):
                raise RuntimeError(f'Unexpected G5 source-preparation range count for layer {layer}, {name}')
            operations[name] = dict(calls_per_forward=1,
                mean_cuda_ms=event.cuda_time_total / (1000 * len(sources)))
        layers.append(dict(layer=layer, operations=operations,
                           mean_cuda_ms=sum(row['mean_cuda_ms'] for row in operations.values())))
    later_ms = sum(row['mean_cuda_ms'] for row in layers[1:])
    first = sources[0][0]
    return dict(layers=layers, source_shape=first[1], source_dtype=first[3],
        same_source_storage_per_forward=True, profiled_forwards=len(sources),
        mean_all_layers_cuda_ms=sum(row['mean_cuda_ms'] for row in layers),
        mean_repeated_layers_cuda_ms=later_ms, threshold_ms=0.5, below_threshold=later_ms < 0.5)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError('Refusing to replace an existing profile')
    base = wide.archive.read_spec(args.model_spec)
    if Path(base['source']) != ROOT:
        raise ValueError('Execute the runner from the selected frozen source')
    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if (checkpoint.get('arm'), checkpoint.get('seed'), checkpoint.get('completed_epochs')) != ('wide', 0, 1):
        raise ValueError('Expected the retained checkpoint from wide arm, seed 0, epoch 1')
    spec = paired_model_spec(base, checkpoint_path, checkpoint)
    del checkpoint
    entry = wide.stage1.benchmark_entry()
    model, _, loaded = wide.stage1.prepare(entry, spec)
    model.float().requires_grad_(False)
    _, loader = wide.validation_loader(spec, batch_size=1, workers=0)
    images, targets = next(iter(loader))
    if images.shape != (1, 3, 640, 640):
        raise ValueError('Expected native batch1 640x640 input')
    images = images.cuda()
    before_state, before_methods = wide.state_stamp(model), wide.restoration_stamp(model)
    with wide.experiment_context(entry, model, spec, 2, 128, collect_stats=False) as contexts, \
            torch.inference_mode(), torch.autocast('cuda', enabled=False):
        for _ in range(WARMUP):
            model(images)
        torch.cuda.synchronize()
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with source_ranges(model) as sources, torch.profiler.profile(activities=activities) as profile:
            for _ in range(PROFILED):
                predictions = model(images)
        entry.validate_predictions(predictions)
    report = source_report(profile, sources)
    execution = wide.execution_report(entry, contexts, WARMUP + PROFILED, WARMUP + PROFILED, 128)
    state_unchanged = wide.state_stamp(model) == before_state
    methods_restored = wide.restoration_stamp(model) == before_methods
    report.update(passed=state_unchanged and methods_restored and loaded['strict_load'],
        image_id=int(targets[0]['image_id'].item()), warmup=WARMUP, execution=execution,
        precision='fp32', state_unchanged=state_unchanged, methods_restored=methods_restored,
        checkpoint=str(checkpoint_path), loaded=loaded, environment=wide.stage1.environment(),
        interpretation='CUDA kernel time in the marked source operations, not end-to-end latency')
    wide.archive.write_json(output, report)
    print(json.dumps({key: report[key] for key in
        ('passed', 'mean_all_layers_cuda_ms', 'mean_repeated_layers_cuda_ms', 'below_threshold')}), flush=True)
    if not report['passed']:
        raise RuntimeError('G5 source profile failed restoration checks; see the saved result')


if __name__ == '__main__':
    main()
