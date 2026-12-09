#!/usr/bin/env python3
"""Measure real C/G5 sampling geometry and separate FP32 timing on the retained model."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import json
import math
from pathlib import Path
import sys

import torch


IMAGE_SIZE = (640, 640)
INPUT_SHAPE = (1, 3, *IMAGE_SIZE)
QUERIES = 300
CHUNK_SIZE = 32
ATTRIBUTION_FORWARDS = 20


@contextmanager
def replace_attribute(owner, name, replacement):
    original = vars(owner).get(name)
    existed = name in vars(owner)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        if existed:
            setattr(owner, name, original)
        else:
            delattr(owner, name)


@contextmanager
def capture_geometry(model, prediction_class):
    """Keep raw grid inputs and results from one forward without replacing outputs."""
    captured = {}
    first = model.refiner.heads[0]
    original_grid = prediction_class._candidate_grid

    def capture_frontend(_module, _inputs, output):
        if 'c_pool' in captured:
            raise RuntimeError('Expected one C frontend call per captured image')
        pool = output['pool']
        captured['c_pool'] = {key: pool[key] for key in ('boxes', 'selected_local')}

    def capture_grid(head, positions, pred_boxes, distribution_valid, image_size):
        result = original_grid(head, positions, pred_boxes, distribution_valid, image_size)
        if head is first:
            if 'g5' in captured or tuple(image_size) != IMAGE_SIZE:
                raise RuntimeError('Expected one first-layer G5 grid at the native image size')
            grid, point_valid, _ = result
            captured['g5'] = (grid, point_valid, pred_boxes)
        return result

    with ExitStack() as stack:
        stack.enter_context(replace_attribute(prediction_class, '_candidate_grid', capture_grid))
        handle = model.frontend.register_forward_hook(capture_frontend)
        stack.callback(handle.remove)
        yield captured


def selected_c_grid(frontend, pool, image_size):
    selected = pool['selected_local'][..., None].expand(-1, -1, 4)
    boxes = pool['boxes'].gather(1, selected).detach()
    # Recompute only coordinates on the same coarse boxes using the original grid code.
    grid, valid = frontend._boundary_grid(boxes, image_size)
    edges = [0, 2, 1, 3]  # C L/R/T/B -> G5 L/T/R/B.
    return grid.reshape(*valid.shape, 2)[0, :, edges], valid[0, :, edges]


def timing_samples(forwards, expected_calls):
    samples = {name: [] for name in expected_calls}
    for intervals in forwards:
        if intervals.keys() != expected_calls.keys():
            raise ValueError('Unexpected attribution ranges in a forward')
        for name, expected in expected_calls.items():
            if len(intervals[name]) != expected:
                raise ValueError(f'{name} expected {expected} calls per forward')
            samples[name].append(sum(start.elapsed_time(end) for start, end in intervals[name]))
    return samples


@contextmanager
def attribution_ranges(model, head_module, prediction_module, expected_calls):
    head = model.refiner.heads[0]
    intervals = defaultdict(list)
    encoding = False
    event_pairs = {}
    for name, calls in expected_calls.items():
        pairs = []
        for _ in range(ATTRIBUTION_FORWARDS * calls):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            end.record()
            pairs.append((start, end))
        event_pairs[name] = iter(pairs)
    torch.cuda.synchronize()

    def measure(name, original):
        def wrapped(*args, **kwargs):
            pair = next(event_pairs[name], None)
            if pair is None:
                raise RuntimeError(f'CUDA event pool exhausted for {name}')
            start, end = pair
            start.record()
            result = original(*args, **kwargs)
            end.record()
            intervals[name].append(pair)
            return result

        return wrapped

    original_encode = head_module.encode_distribution_candidates
    original_sample = prediction_module.F.grid_sample
    measured_sample = measure('g5_layer_0/grid_sample', original_sample)

    def encode(projected, grid, point_valid, batch_indices, strip_encoder, *args, **kwargs):
        nonlocal encoding
        encoding = strip_encoder is head.strip_encoder
        try:
            return original_encode(projected, grid, point_valid, batch_indices, strip_encoder,
                                   *args, **kwargs)
        finally:
            encoding = False

    def sample(*args, **kwargs):
        return (measured_sample if encoding else original_sample)(*args, **kwargs)

    targets = [('c_frontend', model.frontend)]
    targets.extend((f'g5_layer_{index}', layer) for index, layer in enumerate(model.refiner.heads))
    targets.extend((f'g5_layer_0/{name}', getattr(head, name))
                   for name in ('projection', 'strip_encoder', 'edge_fusion'))
    with ExitStack() as stack:
        for name, module in targets:
            stack.enter_context(replace_attribute(module, 'forward', measure(name, module.forward)))
        stack.enter_context(replace_attribute(head_module, 'encode_distribution_candidates', encode))
        stack.enter_context(replace_attribute(prediction_module.F, 'grid_sample', sample))
        yield intervals


@contextmanager
def retained_caches(entry, model, spec):
    from tools.shared_g5_inference_fastpath import SharedG5InferenceFastpath

    with entry.cache_context(model, spec) as diagnostic, SharedG5InferenceFastpath(
            model, cache_support=True, cache_zero=True) as fastpath:
        yield diagnostic, fastpath


def cache_report(entry, caches, forwards):
    from tools.profile_shared_g5_inference import checked_counts
    from tools.validate_shared_g5_fastpath import fastpath_effective

    diagnostic, fastpath = caches
    report = fastpath.report()
    if not fastpath_effective(report, 'both', forwards, benchmark=True):
        raise RuntimeError('Retained support and zero caches did not match the expected execution')
    return dict(shared_evidence=checked_counts(entry, diagnostic, forwards, CHUNK_SIZE),
                fastpath=report)


def geometry_phase(entry, model, spec, image_count, prediction_class):
    from src.core import YAMLConfig
    from tools.c_g5_boundary_geometry import GeometryAccumulator
    from tools.profile_shared_g5_inference import compare_outputs

    config = Path(spec['source']) / spec['config']
    cfg = YAMLConfig(str(config))
    val = cfg.yaml_cfg['val_dataloader']
    val.pop('batch_size', None)
    val.update(total_batch_size=1, num_workers=0, shuffle=False, drop_last=False)
    loader = cfg.val_dataloader
    dataset_size = len(loader.dataset)
    if dataset_size != 548 or not 1 <= image_count <= dataset_size:
        raise ValueError('Expected 548 validation items and 1–548 selected images')
    indices = [round(i * (dataset_size - 1) / max(1, image_count - 1))
               for i in range(image_count)]
    accumulator = GeometryAccumulator(image_size=IMAGE_SIZE)
    rows = []

    with retained_caches(entry, model, spec) as caches:
        for processed, index in enumerate(indices, start=1):
            images, targets = loader.collate_fn([loader.dataset[index]])
            if tuple(images.shape) != INPUT_SHAPE or images.dtype != torch.float32:
                raise ValueError('Expected native FP32 validation preprocessing at 640x640')
            images = images.cuda()
            if not rows:
                reference = model(images)
                entry.validate_predictions(reference)
            with capture_geometry(model, prediction_class) as captured:
                output = model(images)
            entry.validate_predictions(output)
            if not rows:
                comparison = compare_outputs(reference, output)
                comparison['passed'] = all(comparison[key]['finite'] and comparison[key]['exact']
                                           for key in ('pred_boxes', 'pred_logits'))
                if not comparison['passed']:
                    raise RuntimeError(f'Capture changed final predictions: {comparison}')
                del reference
            del output

            c_grid, c_valid = selected_c_grid(model.frontend, captured['c_pool'], IMAGE_SIZE)
            g5_grid, g5_valid, g5_boxes = captured['g5']
            if c_grid.shape != (QUERIES, 4, 3, 3, 2) or g5_grid.shape != (QUERIES, 4, 33, 5, 7, 2):
                raise ValueError('Captured C or first-layer G5 grid differs from the retained architecture')
            geometry = accumulator.update(c_grid.cpu(), c_valid.cpu(),
                                          (g5_grid.cpu() + 1) * 0.5, g5_valid.cpu(), g5_boxes.cpu())
            rows.append(dict(dataset_index=index, image_id=int(targets[0]['image_id']),
                             image_path=targets[0].get('image_path'), geometry=geometry))
            if processed % 8 == 0 or processed == image_count:
                print(f'Geometry complete for {processed}/{image_count} images', flush=True)

    return dict(dataset_size=dataset_size, selection='evenly spaced indices in dataset order',
                images=rows, aggregate=accumulator.summarize(),
                capture_equivalence=dict(dataset_index=indices[0], image_id=rows[0]['image_id'],
                                         **comparison),
                caches=cache_report(entry, caches, image_count + 1))


def attribution_phase(entry, model, spec, images, head_module, prediction_module):
    expected = {'c_frontend': 1, **{f'g5_layer_{index}': 1 for index in range(6)},
                'g5_layer_0/projection': 1}
    for name in ('grid_sample', 'strip_encoder', 'edge_fusion'):
        expected[f'g5_layer_0/{name}'] = math.ceil(QUERIES / CHUNK_SIZE)
    forwards = []
    with retained_caches(entry, model, spec) as caches:
        model(images)
        with attribution_ranges(model, head_module, prediction_module, expected) as intervals:
            for _ in range(ATTRIBUTION_FORWARDS):
                model(images)
                forwards.append(dict(intervals))
                intervals.clear()
            torch.cuda.synchronize()

    samples = timing_samples(forwards, expected)
    return dict(warmup=1, forwards=ATTRIBUTION_FORWARDS,
                note='Instrumented CUDA-event intervals are inclusive. Parent and child ranges overlap.',
                ranges={name: dict(calls_per_forward=expected[name], samples_ms=values,
                                   **entry.summarize_ms(values)) for name, values in samples.items()},
                caches=cache_report(entry, caches, ATTRIBUTION_FORWARDS + 1))


def main(args):
    output = Path(args.output_dir).resolve() / 'diagnostic.json'
    if output.exists():
        raise ValueError(f'Existing diagnostic report: {output}')
    spec = json.loads(Path(args.model_spec).read_text())
    source = Path(spec['source']).resolve()
    if source != Path(__file__).resolve().parents[1]:
        raise ValueError('Run the diagnostic inside the selected frozen source')
    if (spec.get('component') != 'ema.module' or spec.get('cache_mode') != 'shared_evidence'
            or Path(spec['checkpoint']).name != 'best_ema.pth'):
        raise ValueError('Expected the archived best_ema.pth ema.module and shared_evidence')
    sys.path.insert(0, str(source))
    from tools import profile_shared_g5_inference as stage1
    from tools.validate_shared_g5_fastpath import state_stamp

    entry = stage1.benchmark_entry()
    model, postprocessor, loaded = stage1.prepare(entry, spec)
    initial_state = state_stamp(model)
    head_module = sys.modules[type(model.refiner.heads[0]).__module__]
    prediction_class = head_module.PredictionStripHead
    prediction_module = sys.modules[prediction_class.__module__]
    generator = torch.Generator(device='cuda:0').manual_seed(0)
    images = torch.rand(INPUT_SHAPE, device='cuda:0', dtype=torch.float32, generator=generator)
    sizes = torch.tensor([IMAGE_SIZE], device='cuda:0', dtype=torch.long)

    print('Starting FP32 benchmark', flush=True)
    with retained_caches(entry, model, spec) as caches:
        benchmark = entry.time_precision(model, postprocessor, images, sizes, 'fp32',
                                         warmup=30, iterations=100, repeats=3)
    benchmark.update(warmup=30, iterations_per_round=100, repeats=3,
                     input='GPU-resident uniform random seed 0',
                     caches=cache_report(entry, caches, 331))

    with torch.inference_mode(), torch.autocast('cuda', enabled=False):
        print(f'Capturing geometry on {args.images} validation images', flush=True)
        geometry = geometry_phase(entry, model, spec, args.images, prediction_class)
        print('Starting CUDA-event attribution', flush=True)
        attribution = attribution_phase(entry, model, spec, images, head_module, prediction_module)

    if state_stamp(model) != initial_state:
        raise RuntimeError('Model parameter or buffer state changed during diagnosis')
    report = dict(passed=True, model_spec=spec, loaded=loaded, environment=stage1.environment(),
                  protocol=dict(precision='fp32', input_shape=INPUT_SHAPE, eval=True,
                                inference_mode=True, ordinary_queries=QUERIES, g5_layers=6,
                                chunk_size=CHUNK_SIZE, weights_unchanged=True),
                  benchmark=benchmark, geometry=geometry, attribution=attribution)
    output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, indent=2, allow_nan=False)
    with output.open('x') as handle:
        handle.write(serialized + '\n')
    print(f'Diagnostic report saved to {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--images', type=int, default=32)
    main(parser.parse_args())
