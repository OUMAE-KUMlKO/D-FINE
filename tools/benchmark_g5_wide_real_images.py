#!/usr/bin/env python3
"""Time original, wide and edge G5 evidence on 16 fixed native validation images."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import statistics
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import evaluate_g5_wide_band as wide
from tools import evaluate_g5_wide_edge_buckets as edge
from tools.evaluate_g5_wide_adaptation import paired_model_spec


CASES = ('original', 'wide_2px', 'edge_2px')
IMAGE_COUNT = 16
WARMUP, ITERATIONS, REPEATS = 5, 10, 3
CALL_COUNTERS = ('grid_sample_calls', 'strip_encoder_calls', 'edge_fusion_calls')


def image_indices(length):
    return [index * (length - 1) // (IMAGE_COUNT - 1) for index in range(IMAGE_COUNT)]


def measurement_order(index):
    shift = index % len(CASES)
    return CASES[shift:] + CASES[:shift]


def preload_images(spec):
    _, loader = wide.validation_loader(spec, batch_size=1, workers=0)
    inputs = []
    for index in image_indices(len(loader.dataset)):
        images, targets = loader.collate_fn([loader.dataset[index]])
        size = targets[0]['orig_size']
        if images.shape != (1, 3, 640, 640) or size.shape != (2,) or not bool((size > 0).all()):
            raise ValueError('Expected native batch1 640x640 input and positive original image size')
        metadata = dict(validation_index=index, image_id=int(targets[0]['image_id'].item()),
                        orig_size_wh=size.tolist())
        inputs.append((images.cuda(), size.unsqueeze(0).cuda(), metadata))
    return inputs


def experiment_context(case, entry, model, spec, collect_stats):
    context = edge.experiment_context if case == 'edge_2px' else wide.experiment_context
    step = None if case == 'original' else edge.STEP_PX
    return context(entry, model, spec, step, edge.QUERY_CHUNK_SIZE, collect_stats=collect_stats)


@contextmanager
def capture_original_masks(model):
    head_module = sys.modules[type(model.refiner.heads[0]).__module__]
    original = head_module.encode_distribution_candidates
    masks = []

    def capture(*args):
        masks.append(args[2])
        return original(*args)

    # Install first so wide encoders call this only for the original fallback.
    head_module.encode_distribution_candidates = capture
    try:
        yield masks
    finally:
        head_module.encode_distribution_candidates = original


def sampling_work(entry, model, spec, image, case):
    with capture_original_masks(model) as masks, \
            experiment_context(case, entry, model, spec, collect_stats=True) as contexts, \
            torch.inference_mode(), torch.autocast('cuda', enabled=False):
        entry.validate_predictions(model(image))
    execution = wide.execution_report(entry, contexts, 1, 1, edge.QUERY_CHUNK_SIZE)
    band = execution['wide_band']
    original_queries = 300 if band is None else band['fallback_queries']
    if sum(len(mask) for mask in masks) != original_queries:
        raise ValueError('Original encoder validity masks do not cover its queries')
    original_valid = sum(int(mask.sum().item()) for mask in masks)
    wide_valid = 0 if band is None else band['encoded_points']
    padded = execution['original_sampling_points'] if band is None else band['actual_sampling_points']
    calls = {name: execution['cache']['layers'][0][name] for name in CALL_COUNTERS}
    return dict(ordinary_queries=300, wide_queries=300 - original_queries,
        original_candidate_queries=original_queries, fallback_queries=0 if band is None else original_queries,
        valid_sampling_points=original_valid + wide_valid, valid_wide_points=wide_valid,
        valid_original_candidate_points=original_valid, padded_sampling_points=padded,
        padded_wide_points=0 if band is None else band['padded_points'],
        fallback_points=0 if band is None else band['fallback_points'],
        bucket_queries=None if band is None else band['bucket_queries'],
        bucket_edges=None if band is None else band.get('bucket_edges'), **calls)


def summarize(rows):
    means = {}
    latency = {}
    for case in CASES:
        samples = [row['cases'][case]['forward_and_postprocess'] for row in rows]
        means[case] = [sample['mean_ms'] for sample in samples]
        medians = [sample['p50_ms'] for sample in samples]
        latency[case] = dict(mean_of_image_means_ms=statistics.fmean(means[case]),
            median_of_image_means_ms=statistics.median(means[case]),
            mean_of_image_p50_ms=statistics.fmean(medians), median_of_image_p50_ms=statistics.median(medians))
    improvements = {}
    for name, reference, candidate in (('wide_vs_original', 'original', 'wide_2px'),
            ('edge_vs_original', 'original', 'edge_2px'), ('edge_vs_wide', 'wide_2px', 'edge_2px')):
        paired = [100 * (a - b) / a for a, b in zip(means[reference], means[candidate])]
        improvements[name] = dict(mean=statistics.fmean(paired), median=statistics.median(paired))
    return dict(latency=latency, paired_improvement_pct=improvements)


def run_benchmark(entry, model, postprocessor, spec):
    inputs = preload_images(spec)
    before_state, before_methods = wide.state_stamp(model), wide.restoration_stamp(model)
    forwards = 1 + WARMUP + ITERATIONS * REPEATS
    rows = []
    for index, (images, sizes, metadata) in enumerate(inputs):
        order = measurement_order(index)
        timings = {}
        calls = {}
        for case in order:
            with experiment_context(case, entry, model, spec, collect_stats=False) as contexts:
                timings[case] = entry.time_precision(model, postprocessor, images, sizes, 'fp32',
                                                     WARMUP, ITERATIONS, REPEATS)
            execution = wide.execution_report(entry, contexts, forwards, forwards, edge.QUERY_CHUNK_SIZE)
            layer = execution['cache']['layers'][0]
            calls[case] = {name: layer[name] for name in CALL_COUNTERS}
        for case in order:
            work = sampling_work(entry, model, spec, images, case)
            if any(calls[case][name] != forwards * work[name] for name in CALL_COUNTERS):
                raise ValueError('Encoding calls differed between timed and statistics forwards')
            timings[case]['sampling'] = work
        rows.append(dict(**metadata, measurement_order=order, cases=timings))
        print(json.dumps(dict(**metadata, measurement_order=order,
            mean_ms={case: timings[case]['forward_and_postprocess']['mean_ms'] for case in CASES})), flush=True)
    state_unchanged = wide.state_stamp(model) == before_state
    methods_restored = wide.restoration_stamp(model) == before_methods
    passed = (len(rows) == IMAGE_COUNT and state_unchanged and methods_restored
              and all(timing['finite_outputs'] for row in rows for timing in row['cases'].values()))
    return dict(passed=passed, images=rows, summary=summarize(rows),
        state_unchanged=state_unchanged, methods_restored=methods_restored,
        protocol=dict(input='16 GPU-resident native validation images, 640x640 batch1',
            selection='Evenly spaced validation indices including both endpoints',
            warmup=WARMUP, iterations_per_round=ITERATIONS, repeats=REPEATS,
            postprocess='Native GPU postprocessor with each image original width and height',
            sampling_counters='One untimed forward per case and image'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError('Refusing to replace an existing result')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('The real-image benchmark requires one GPU process')
    base = wide.archive.read_spec(args.model_spec)
    if Path(base['source']) != ROOT:
        raise ValueError('Execute the runner from the selected frozen source')
    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if (checkpoint.get('arm'), checkpoint.get('seed'), checkpoint.get('completed_epochs')) != ('wide', 0, 1):
        raise ValueError('Expected the retained checkpoint from wide arm, seed 0, epoch 1')
    spec = paired_model_spec(base, checkpoint_path, checkpoint)
    spec['expected_checkpoint_metadata']['seed'] = 0
    del checkpoint
    entry = wide.stage1.benchmark_entry()
    model, postprocessor, loaded = wide.stage1.prepare(entry, spec)
    model.float().requires_grad_(False)
    report = run_benchmark(entry, model, postprocessor, spec)
    report.update(precision='fp32', requires_grad=False, weight_source='seed0_wide_epoch1_raw',
        checkpoint=str(checkpoint_path), loaded=loaded, environment=wide.stage1.environment())
    report['passed'] = report['passed'] and loaded['strict_load']
    wide.archive.write_json(output, report)
    print(json.dumps(dict(passed=report['passed'], output=str(output), **report['summary'])), flush=True)
    if not report['passed']:
        raise RuntimeError('Wide real-image benchmark failed; see the saved result')


if __name__ == '__main__':
    main()
