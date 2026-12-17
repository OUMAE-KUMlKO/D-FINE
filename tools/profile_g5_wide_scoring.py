#!/usr/bin/env python3
"""Measure current wide-G5 scoring, without modifying the accepted architecture."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import statistics
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import evaluate_g5_wide_band as wide
from tools.evaluate_g5_wide_adaptation import paired_model_spec

PREFIX = 'wide_scoring/'
WARMUP, BARE_REPEATS, EVENT_REPEATS, PROFILE_REPEATS = 5, 5, 20, 2
DISJOINT = ('distribution_geometry', 'candidate_grid', 'projection', 'encode',
            'query_projection', 'score_head', 'decode_integral', 'decode_boxes', 'decode_support')


def scoring_bound(times):
    heads = sum(times[f'layer{layer}/head'] for layer in range(6))
    score = sum(times[f'layer{layer}/score_head'] for layer in range(6))
    query = sum(times[f'layer{layer}/query_projection'] for layer in range(6))
    return dict(six_heads_ms=heads, score_head_ms=score, query_projection_ms=query,
        score_plus_query_ms=score + query, score_share_of_heads_pct=100 * score / heads,
        score_only_zero_cost_forward_upper_bound_pct=100 * score / times['forward'],
        score_plus_query_zero_cost_forward_upper_bound_pct=100 * (score + query) / times['forward'],
        score_only_ideal_half_time_forward_gain_pct=50 * score / times['forward'])


class Ranges:
    """Record preallocated events or profiler ranges, never both in one pass."""

    def __init__(self, mode, capacities=None, repeats=1):
        self.mode, self.calls, self.values = mode, Counter(), defaultdict(list)
        self.active_layer, self.stack, self.restores = None, [], []
        self.pool = {}
        self.repeats = repeats
        if mode == 'events':
            for name, capacity in capacities.items():
                self.pool[name] = [(torch.cuda.Event(enable_timing=True),
                                    torch.cuda.Event(enable_timing=True))
                                   for _ in range(capacity * repeats)]
            # CUDA event construction is lazy: materialize before timing.
            for pairs in self.pool.values():
                for begin, end in pairs:
                    begin.record()
                    end.record()
            torch.cuda.synchronize()

    @contextmanager
    def mark(self, name):
        slot = self.calls[name]
        self.calls[name] += 1
        self.stack.append(name)
        try:
            if self.mode == 'events':
                begin, end = self.pool[name][slot]
                begin.record()
                try:
                    yield
                finally:
                    end.record()
            elif self.mode == 'profiler':
                with torch.profiler.record_function(PREFIX + name):
                    yield
            else:
                yield
        finally:
            self.stack.pop()

    def summary(self):
        torch.cuda.synchronize()
        result = {}
        for name, pairs in self.pool.items():
            if self.calls[name] != len(pairs):
                raise ValueError(f'Range count changed: {name}: {self.calls[name]} != {len(pairs)}')
            per_forward = len(pairs) // self.repeats
            samples = [sum(begin.elapsed_time(end) for begin, end in
                           pairs[index * per_forward:(index + 1) * per_forward])
                       for index in range(self.repeats)]
            result[name] = dict(mean_ms=statistics.fmean(samples), median_ms=statistics.median(samples),
                                calls_per_forward=per_forward, samples_ms=samples)
        return result

    def replace(self, owner, attribute, wrapped):
        existed, previous = attribute in vars(owner), vars(owner).get(attribute)
        self.restores.append((owner, attribute, existed, previous))
        setattr(owner, attribute, staticmethod(wrapped) if isinstance(previous, staticmethod) else wrapped)

    def wrap(self, owner, attribute, category, layer=None, head=False, unnested=False):
        original = getattr(owner, attribute)

        def wrapped(*args, **kwargs):
            current = layer if layer is not None else self.active_layer
            if current is None or (unnested and self.stack[-1:] != [f'layer{current}/head']):
                return original(*args, **kwargs)
            previous = self.active_layer
            if head:
                self.active_layer = layer
            try:
                with self.mark(f'layer{current}/{category}'):
                    return original(*args, **kwargs)
            finally:
                if head:
                    self.active_layer = previous

        self.replace(owner, attribute, wrapped)

    @contextmanager
    def install(self, model):
        heads = model.refiner.heads
        head_module = sys.modules[type(heads[0]).__module__]
        try:
            for layer, head in enumerate(heads):
                self.wrap(head, 'forward', 'head', layer, head=True)
                for name in ('query_projection', 'score_head'):
                    self.wrap(getattr(head, name), 'forward', name, layer)
                if self.mode == 'profiler':
                    for index, name in enumerate(('score_linear_in', 'score_relu', 'score_linear_out')):
                        self.wrap(head.score_head[index], 'forward', name, layer)
            for name in ('projection', 'strip_encoder', 'edge_fusion'):
                self.wrap(getattr(heads[0], name), 'forward', name, 0)
            self.wrap(head_module.PredictionStripHead, '_distribution_geometry', 'distribution_geometry')
            self.wrap(head_module.PredictionStripHead, '_candidate_grid', 'candidate_grid')
            self.wrap(head_module, 'encode_distribution_candidates', 'encode')
            self.wrap(head_module.Integral, 'forward', 'decode_integral', unnested=True)
            self.wrap(head_module, 'distance2bbox', 'decode_boxes')
            self.wrap(head_module, 'weighting_function', 'decode_support')
            yield self
        finally:
            for owner, attribute, existed, previous in reversed(self.restores):
                if existed:
                    setattr(owner, attribute, previous)
                else:
                    delattr(owner, attribute)
            self.restored = all((attribute in vars(owner)) == existed
                and (not existed or vars(owner)[attribute] is previous)
                for owner, attribute, existed, previous in self.restores)


def snapshot(entry, predictions, evidence):
    entry.validate_predictions(predictions)
    if (len(evidence) != 6 or any(value is not evidence[0] for value in evidence)
            or evidence[0].shape != (300, 4, 33, 64)
            or not bool(torch.isfinite(evidence[0]).all())):
        raise ValueError('Expected exactly shared finite [300,4,33,64] pre-gate evidence')
    return {**{name: predictions[name].detach().cpu() for name in wide.PREDICTIONS},
            'pre_gate_evidence': evidence[0].detach().cpu()}


def compare(reference, candidate):
    return {name: dict(exact=torch.equal(value, candidate[name]),
                       max_abs=float((value - candidate[name]).abs().max()))
            for name, value in reference.items()}


def run_forward(model, postprocessor, images, sizes, ranges):
    with ranges.mark('forward_and_postprocess'):
        with ranges.mark('forward'):
            predictions = model(images)
        postprocessor(predictions, sizes)
    return predictions


def profiler_summary(profile):
    """Kernel lists belong to CPU operators; visit descendants exactly once per range."""
    rows = defaultdict(lambda: dict(calls=0, cuda_ms=0., kernels=Counter(), scalar_sync=Counter()))
    for event in profile.events():
        if not event.name.startswith(PREFIX):
            continue
        row = rows[event.name[len(PREFIX):]]
        row['calls'] += 1
        pending = [event]
        while pending:
            child = pending.pop()
            if any(token in child.name for token in
                   ('_local_scalar_dense', 'aten::item', 'cudaMemcpy', 'cudaStreamSynchronize',
                    'cudaDeviceSynchronize')):
                row['scalar_sync'][child.name] += 1
            for kernel in child.kernels:
                row['cuda_ms'] += kernel.duration / 1000
                row['kernels'][kernel.name] += 1
            pending.extend(child.cpu_children)
    return {name: dict(calls_per_forward=row['calls'] / PROFILE_REPEATS,
        mean_kernel_ms=row['cuda_ms'] / PROFILE_REPEATS,
        kernel_launches_per_forward=sum(row['kernels'].values()) / PROFILE_REPEATS,
        scalar_sync_operations_per_forward={key: value / PROFILE_REPEATS
                                             for key, value in row['scalar_sync'].items()},
        kernels=[dict(name=key, launches_per_forward=value / PROFILE_REPEATS)
                 for key, value in row['kernels'].most_common()])
            for name, row in rows.items()}


def measured_image(entry, model, postprocessor, spec, images, sizes, metadata):
    with wide.experiment_context(entry, model, spec, 2., 128, collect_stats=False) as contexts, \
            torch.inference_mode(), torch.autocast('cuda', enabled=False):
        for _ in range(WARMUP):
            postprocessor(model(images), sizes)
        bare = Ranges('events', {'forward': 1, 'forward_and_postprocess': 1}, BARE_REPEATS)
        for iteration in range(BARE_REPEATS):
            if iteration == BARE_REPEATS - 1:
                with wide.capture_evidence(model) as evidence:
                    predictions = run_forward(model, postprocessor, images, sizes, bare)
            else:
                predictions = run_forward(model, postprocessor, images, sizes, bare)
        bare_timing = bare.summary()
        reference = snapshot(entry, predictions, evidence)
        del evidence, predictions
        counts = Ranges('count')
        with counts.install(model), wide.capture_evidence(model) as evidence:
            predictions = run_forward(model, postprocessor, images, sizes, counts)
        checks = {'count_ranges': compare(reference, snapshot(entry, predictions, evidence))}
        del evidence, predictions
        timing = Ranges('events', counts.calls, EVENT_REPEATS)
        with timing.install(model):
            for iteration in range(EVENT_REPEATS):
                if iteration == EVENT_REPEATS - 1:
                    with wide.capture_evidence(model) as evidence:
                        predictions = run_forward(model, postprocessor, images, sizes, timing)
                else:
                    predictions = run_forward(model, postprocessor, images, sizes, timing)
        event_timing = timing.summary()
        checks['cuda_event_ranges'] = compare(reference, snapshot(entry, predictions, evidence))
        del evidence, predictions
        profiled = Ranges('profiler')
        with profiled.install(model), torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
            for iteration in range(PROFILE_REPEATS):
                if iteration == PROFILE_REPEATS - 1:
                    with wide.capture_evidence(model) as evidence:
                        predictions = run_forward(model, postprocessor, images, sizes, profiled)
                else:
                    predictions = run_forward(model, postprocessor, images, sizes, profiled)
            torch.cuda.synchronize()
        checks['profiler_ranges'] = compare(reference, snapshot(entry, predictions, evidence))
        del evidence, predictions
        kernels = profiler_summary(profile)
        del profile
        with wide.capture_evidence(model) as evidence:
            predictions = model(images)
        checks['after_restoration'] = compare(reference, snapshot(entry, predictions, evidence))
    forwards = WARMUP + BARE_REPEATS + 1 + EVENT_REPEATS + PROFILE_REPEATS + 1
    execution = wide.execution_report(entry, contexts, forwards, forwards, 128)
    medians = {name: row['median_ms'] for name, row in event_timing.items()}
    bound = scoring_bound(medians)
    bound['score_only_zero_cost_bare_forward_upper_bound_pct'] = (
        100 * bound['score_head_ms'] / bare_timing['forward']['median_ms'])
    bound['score_plus_query_zero_cost_bare_forward_upper_bound_pct'] = (
        100 * bound['score_plus_query_ms'] / bare_timing['forward']['median_ms'])
    unclassified = []
    for layer in range(6):
        classified = sum(medians.get(f'layer{layer}/{name}', 0.) for name in DISJOINT)
        kernel_classified = sum(kernels.get(f'layer{layer}/{name}', {}).get('mean_kernel_ms', 0.)
                                for name in DISJOINT)
        unclassified.append(dict(layer=layer,
            elapsed_ms=medians[f'layer{layer}/head'] - classified,
            kernel_ms=kernels[f'layer{layer}/head']['mean_kernel_ms'] - kernel_classified))
    passed = (counts.restored and timing.restored and profiled.restored
              and all(value['exact'] for phase in checks.values() for value in phase.values()))
    return dict(**metadata, passed=passed, exactness=checks, events=event_timing,
        bare_events=bare_timing, profiler=kernels, bound=bound,
        instrumentation_forward_median_change_pct=100 * (
            medians['forward'] / bare_timing['forward']['median_ms'] - 1),
        unclassified_head_time=unclassified, execution=execution,
        all_instrumentation_methods_restored=counts.restored and timing.restored and profiled.restored)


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
        raise ValueError('Execute from the selected frozen source')
    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if (checkpoint.get('arm'), checkpoint.get('seed'), checkpoint.get('completed_epochs')) != ('wide', 0, 1):
        raise ValueError('Expected seed0 wide epoch1 raw model')
    spec = paired_model_spec(base, checkpoint_path, checkpoint)
    spec['expected_checkpoint_metadata']['seed'] = 0
    del checkpoint
    entry = wide.stage1.benchmark_entry()
    model, postprocessor, loaded = wide.stage1.prepare(entry, spec)
    model.float().requires_grad_(False)
    architecture = []
    for head in model.refiner.heads:
        shape = [(module.in_features, module.out_features) for module in head.score_head
                 if isinstance(module, torch.nn.Linear)]
        if (shape != [(73, 64), (64, 1)] or head.query_fusion != 'channel_gate'
                or head.use_log_prior):
            raise ValueError(f'Expected retained 73→64→1 score head without log prior, got {shape}')
        architecture.append(dict(score_linear_shapes=shape, hidden_dim=head.hidden_dim,
            query_projection_shape=[head.query_projection.in_features, head.query_projection.out_features],
            query_fusion=head.query_fusion, use_log_prior=head.use_log_prior))
    _, loader = wide.validation_loader(spec, batch_size=1, workers=0)
    inputs = []
    for index in [i * (len(loader.dataset) - 1) // 3 for i in range(4)]:
        images, targets = loader.collate_fn([loader.dataset[index]])
        if images.shape != (1, 3, 640, 640):
            raise ValueError('Expected native 640×640 batch1 images')
        inputs.append((images.cuda(), targets[0]['orig_size'].unsqueeze(0).cuda(),
                       dict(validation_index=index, image_id=int(targets[0]['image_id'].item()))))
    before_state, before_methods = wide.state_stamp(model), wide.restoration_stamp(model)
    rows = []
    for images, sizes, metadata in inputs:
        row = measured_image(entry, model, postprocessor, spec, images, sizes, metadata)
        rows.append(row)
        print(json.dumps(dict(**metadata, passed=row['passed'], bound=row['bound'],
                              instrumentation_forward_median_change_pct=
                              row['instrumentation_forward_median_change_pct'])), flush=True)
    state_unchanged = wide.state_stamp(model) == before_state
    methods_restored = wide.restoration_stamp(model) == before_methods
    summary = {name: statistics.median(row['bound'][name] for row in rows)
               for name in rows[0]['bound']}
    summary.update(bare_forward_median_ms=statistics.median(
        row['bare_events']['forward']['median_ms'] for row in rows),
        instrumented_forward_median_ms=statistics.median(
            row['events']['forward']['median_ms'] for row in rows))
    report = dict(passed=state_unchanged and methods_restored and loaded['strict_load']
        and all(row['passed'] for row in rows), images=rows, summary=summary,
        state_unchanged=state_unchanged, methods_restored=methods_restored,
        loaded=loaded, model_spec=spec, architecture=architecture,
        environment=wide.stage1.environment(), protocol=dict(
            images='Four evenly spaced native validation images including endpoints',
            warmup=WARMUP, bare_repeats=BARE_REPEATS, cuda_event_repeats=EVENT_REPEATS,
            profiler_repeats=PROFILE_REPEATS, precision='fp32', step_px=2., wide_chunk_size=128,
            cache='shared_evidence + support/zero', postprocess='native GPU',
            events='Preallocated/materialized CUDA events; no profiler active during elapsed timing',
            profiler='Sum descendant CUDA kernel durations once per range; nested ranges never added to parents',
            residual='Unclassified head time includes gate/elementwise work, synchronization and launch gaps; not gate attribution',
            bound='Optimistic measured score/query module elimination estimate using instrumented timing; excludes gate, gather and cat and is not a strict bound for the whole 32-d branch',
            half_time='Illustrative 50% score-module time reduction only; not the MAC ratio or a prediction for a 32-d MLP'))
    wide.archive.write_json(output, report)
    print(json.dumps(dict(output=str(output), passed=report['passed'], summary=summary)), flush=True)
    if not report['passed']:
        raise RuntimeError('Scoring profile failed exactness or restoration checks')


if __name__ == '__main__':
    main()
