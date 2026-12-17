#!/usr/bin/env python3
"""Disjoint, semantics-preserving profiling of the frozen wide/scalar-cache G5."""

import argparse
import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
import inspect
import json
from pathlib import Path
import statistics
import sys
import textwrap

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import evaluate_g5_wide_band as wide
from tools.evaluate_g5_scalar_validation_cache import contexts, validated_counts, methods_stamp
from tools.evaluate_g5_wide_adaptation import paired_model_spec

PREFIX = 'remaining_g5/'
WARMUP, SAMPLES, PROFILE_SAMPLES = 30, 30, 2
MARKER = '_remaining_g5_phase'
BOUNDARIES = (
    ('input_cast', 'original'), ('distribution_geometry', 'positions'),
    ('candidate_grid', 'grid'), ('prior_validity', 'k'),
    ('source_validity', 'feature_finite'), ('input_validity', 'input_valid'),
    ('zero_and_empty', 'zero'), ('source_sanitize', 'source'),
    ('query_box_sanitize', 'safe_query'), ('evidence_encode', 'candidate_features'),
    ('query_projection', 'query_features'), ('edge_geometry_offsets', 'edge_features'),
    ('gate_concat', 'if_channel_gate'), ('score_head', 'delta'),
    ('residual_mask', 'correction_valid'), ('decode_refs', 'safe_refs'),
    ('decode_valid_branch', 'if_input_valid'), ('decode_support', 'support'),
    ('decode_integral', 'distances'), ('decode_boxes', 'decoded'),
    ('final_mask_results', 'valid'),
)


def statement_key(node):
    if isinstance(node, ast.Assign):
        target = node.targets[0]
        return target.id if isinstance(target, ast.Name) else target.elts[0].id
    if isinstance(node, ast.If):
        test = ast.unparse(node.test)
        if test == "self.query_fusion == 'channel_gate'":
            return 'if_channel_gate'
        if test == 'bool(input_valid.any())':
            return 'if_input_valid'
    return None


def wrap_statements(name, nodes):
    call = ast.Call(ast.Name(MARKER, ast.Load()),
                    [ast.Name('self', ast.Load()), ast.Constant(name)], [])
    return ast.With([ast.withitem(call)], nodes)


def instrument_tree(source):
    """Only add with-statements; removing them must recover the exact input AST."""
    original = ast.parse(textwrap.dedent(source))
    tree = deepcopy(original)
    function = tree.body[0]
    autocast = function.body[-1]
    if not isinstance(autocast, ast.With) or len(function.args.args) != 6:
        raise ValueError('Expected the frozen five-argument head forward')
    groups, cursor = [], 0
    for statement in autocast.body:
        key = statement_key(statement)
        if cursor < len(BOUNDARIES) and key == BOUNDARIES[cursor][1]:
            groups.append((BOUNDARIES[cursor][0], []))
            cursor += 1
        if not groups:
            raise ValueError('Unexpected statements before the first phase')
        groups[-1][1].append(statement)
    if cursor != len(BOUNDARIES):
        raise ValueError(f'Missing frozen forward boundaries: {BOUNDARIES[cursor:]}')
    autocast.body = [wrap_statements(name, body) for name, body in groups]
    function.body = [wrap_statements('shape_setup', function.body[:-1]), autocast]

    class RemoveMarkers(ast.NodeTransformer):
        def visit_With(self, node):
            self.generic_visit(node)
            expression = node.items[0].context_expr
            if isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name) \
                    and expression.func.id == MARKER:
                return node.body
            return node

    stripped = RemoveMarkers().visit(deepcopy(tree))
    if ast.dump(stripped, include_attributes=False) != ast.dump(original, include_attributes=False):
        raise AssertionError('Profiling changed the original head AST')
    return ast.fix_missing_locations(tree)


class Ranges:
    def __init__(self, mode, capacities=None):
        self.mode, self.calls, self.restores = mode, Counter(), []
        self.pool = {}
        if mode == 'events':
            for name, count in capacities.items():
                self.pool[name] = [(torch.cuda.Event(enable_timing=True),
                                    torch.cuda.Event(enable_timing=True)) for _ in range(count * SAMPLES)]
            for pairs in self.pool.values():
                for begin, end in pairs:
                    begin.record()
                    end.record()
            torch.cuda.synchronize()

    @contextmanager
    def mark(self, name):
        slot = self.calls[name]
        self.calls[name] += 1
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

    def replace(self, owner, name, value):
        self.restores.append((owner, name, name in vars(owner), vars(owner).get(name)))
        setattr(owner, name, value)

    def wrap(self, owner, name, label):
        original = getattr(owner, name)

        def wrapped(*args, **kwargs):
            with self.mark(label):
                return original(*args, **kwargs)
        self.replace(owner, name, wrapped)

    @contextmanager
    def head_ast(self, model):
        cls = type(model.refiner.heads[0])
        original = cls.forward
        namespace = original.__globals__
        layers = {id(head): layer for layer, head in enumerate(model.refiner.heads)}
        if MARKER in namespace:
            raise RuntimeError('Profiler marker already installed')
        namespace[MARKER] = lambda head, phase: self.mark(f'layer{layers[id(head)]}/{phase}')
        tree = instrument_tree(inspect.getsource(original))
        tree.body[0].name = '_remaining_g5_forward'
        exec(compile(tree, '<frozen-g5-with-ranges>', 'exec'), namespace)
        instrumented = namespace.pop('_remaining_g5_forward')
        cls.forward = instrumented
        try:
            yield
        finally:
            cls.forward = original
            del namespace[MARKER]

    @contextmanager
    def modules(self, model):
        try:
            for attribute, label in (('backbone', 'backbone'), ('encoder', 'encoder'),
                                     ('frontend', 'c_frontend'), ('decoder', 'decoder_inclusive')):
                self.wrap(getattr(model, attribute), 'forward', label)
            for layer, head in enumerate(model.refiner.heads):
                self.wrap(head, 'forward', f'layer{layer}/head')
            yield
        finally:
            for owner, name, existed, value in reversed(self.restores):
                if existed:
                    setattr(owner, name, value)
                else:
                    delattr(owner, name)

    def summary(self):
        torch.cuda.synchronize()
        result = {}
        for name, pairs in self.pool.items():
            if self.calls[name] != len(pairs):
                raise RuntimeError(f'Unexpected event count for {name}')
            count = len(pairs) // SAMPLES
            values = [sum(a.elapsed_time(b) for a, b in pairs[i * count:(i + 1) * count])
                      for i in range(SAMPLES)]
            result[name] = dict(mean_ms=statistics.fmean(values), median_ms=statistics.median(values),
                                calls_per_forward=count, samples_ms=values)
        return result


def snapshot(entry, predictions, evidence):
    entry.validate_predictions(predictions)
    if len(evidence) != 6 or any(value is not evidence[0] for value in evidence):
        raise ValueError('Expected six references to the one shared pre-gate evidence')
    return {**{key: predictions[key].detach().cpu() for key in wide.PREDICTIONS},
            'pre_gate_evidence': evidence[0].detach().cpu()}


def compare(reference, current):
    return {key: dict(exact=torch.equal(value, current[key]),
                      max_abs=float((value - current[key]).abs().max()))
            for key, value in reference.items()}


def forward(model, postprocessor, images, sizes, ranges):
    with ranges.mark('forward_and_postprocess'):
        with ranges.mark('forward'):
            predictions = model(images)
        with ranges.mark('postprocess'):
            postprocessor(predictions, sizes)
    return predictions


def bare_measure(entry, model, postprocessor, spec, images, sizes):
    with contexts(entry, model, spec, True) as active:
        for _ in range(WARMUP):
            postprocessor(model(images), sizes)
        ranges = Ranges('events', {'forward': 1, 'forward_and_postprocess': 1, 'postprocess': 1})
        for _ in range(SAMPLES):
            forward(model, postprocessor, images, sizes, ranges)
        timings = ranges.summary()
        with wide.capture_evidence(model) as evidence:
            predictions = model(images)
        values = snapshot(entry, predictions, evidence)
    count = WARMUP + SAMPLES + 1
    return dict(events=timings, execution=validated_counts(entry, active, count, count)), values


def profiler_rows(profile):
    rows = defaultdict(lambda: dict(calls=0, kernel_us=0., cpu_us=0., kernel_names=Counter(), kernel_times=Counter(),
        runtime_us=Counter(), runtime_calls=Counter(), operators_us=Counter(), scalar_reads=0))
    for event in profile.events():
        if not event.name.startswith(PREFIX):
            continue
        name = event.name[len(PREFIX):]
        for label, exclude in [(name, False)] + ([('decoder_excluding_c_g5', True)]
                                                if name == 'decoder_inclusive' else []):
            row = rows[label]
            row['calls'] += 1
            pending = [event]
            while pending:
                child = pending.pop()
                if exclude and child is not event and child.name.startswith(PREFIX) and (
                        child.name == PREFIX + 'c_frontend' or child.name.endswith('/head')):
                    continue
                # Self host time partitions the tree; includes profiler overhead and waits.
                row['cpu_us'] += child.self_cpu_time_total
                for kernel in child.kernels:
                    row['kernel_us'] += kernel.duration
                    row['kernel_names'][kernel.name] += 1
                    row['kernel_times'][kernel.name] += kernel.duration
                if child.name.startswith(('cuda', 'cuLaunch')):
                    row['runtime_us'][child.name] += child.self_cpu_time_total
                    row['runtime_calls'][child.name] += 1
                if child.name.startswith('aten::'):
                    row['operators_us'][child.name] += child.self_cpu_time_total
                if child.name == 'aten::_local_scalar_dense':
                    row['scalar_reads'] += 1
                pending.extend(child.cpu_children)
    return {name: dict(calls_per_forward=row['calls'] / PROFILE_SAMPLES,
        device_activity_ms=row['kernel_us'] / (1000 * PROFILE_SAMPLES),
        compute_kernel_ms=sum(value for key, value in row['kernel_times'].items()
                              if not is_memory_activity(key)) / (1000 * PROFILE_SAMPLES),
        profiled_host_interval_ms=row['cpu_us'] / (1000 * PROFILE_SAMPLES),
        scalar_reads_per_forward=row['scalar_reads'] / PROFILE_SAMPLES,
        device_activities_per_forward=sum(row['kernel_names'].values()) / PROFILE_SAMPLES,
        compute_kernel_launches_per_forward=sum(value for key, value in row['kernel_names'].items()
                                                if not is_memory_activity(key)) / PROFILE_SAMPLES,
        runtime={key: dict(host_ms=value / (1000 * PROFILE_SAMPLES),
                           calls_per_forward=row['runtime_calls'][key] / PROFILE_SAMPLES)
                 for key, value in row['runtime_us'].items()},
        top_operator_self_host_ms={key: value / (1000 * PROFILE_SAMPLES)
                                  for key, value in row['operators_us'].most_common(8)},
        device_activities=[dict(name=key, calls_per_forward=row['kernel_names'][key] / PROFILE_SAMPLES,
                      device_ms=value / (1000 * PROFILE_SAMPLES), memory_activity=is_memory_activity(key))
                 for key, value in row['kernel_times'].most_common()])
        for name, row in rows.items()}


def is_memory_activity(name):
    return name.startswith(('Memcpy', 'Memset', '[CUDA memcpy', '[CUDA memset'))


def event_partition(events):
    # Difference is formed sample-by-sample before summarizing, never between medians.
    samples = {name: row['samples_ms'] for name, row in events.items()}
    heads = [f'layer{i}/head' for i in range(6)]
    samples['g5_heads'] = [sum(samples[name][i] for name in heads) for i in range(SAMPLES)]
    samples['decoder_excluding_c_g5'] = [samples['decoder_inclusive'][i]
        - samples['c_frontend'][i] - samples['g5_heads'][i] for i in range(SAMPLES)]
    names = ['backbone', 'encoder', 'c_frontend', 'g5_heads', 'decoder_excluding_c_g5']
    samples['forward_other'] = [samples['forward'][i] - sum(samples[name][i] for name in names)
                                for i in range(SAMPLES)]
    return {name: dict(mean_ms=statistics.fmean(samples[name]),
                      median_ms=statistics.median(samples[name])) for name in names + ['forward_other']}


def measured_image(entry, model, postprocessor, spec, images, sizes, metadata):
    before, reference = bare_measure(entry, model, postprocessor, spec, images, sizes)
    checks = {}
    counting = Ranges('count')
    with counting.head_ast(model), contexts(entry, model, spec, True), counting.modules(model), \
            wide.capture_evidence(model) as evidence:
        predictions = forward(model, postprocessor, images, sizes, counting)
    checks['ast_without_timing'] = compare(reference, snapshot(entry, predictions, evidence))
    timing = Ranges('events', counting.calls)
    with timing.head_ast(model), contexts(entry, model, spec, True) as active, timing.modules(model):
        # Warm up the identical wrapper path without consuming measured event slots.
        timing.mode = 'count'
        for _ in range(WARMUP):
            forward(model, postprocessor, images, sizes, timing)
        timing.mode = 'events'
        timing.calls.clear()
        torch.cuda.synchronize()
        for _ in range(SAMPLES):
            predictions = forward(model, postprocessor, images, sizes, timing)
        events = timing.summary()
        timing.mode = 'count'
        with wide.capture_evidence(model) as evidence:
            predictions = model(images)
        checks['cuda_events'] = compare(reference, snapshot(entry, predictions, evidence))
    execution = validated_counts(entry, active, WARMUP + SAMPLES + 1, WARMUP + SAMPLES + 1)
    profiled = Ranges('profiler')
    with profiled.head_ast(model), contexts(entry, model, spec, True), profiled.modules(model):
        profiled.mode = 'count'
        for _ in range(5):
            model(images)
        profiled.mode = 'profiler'
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA]) as profile:
            for _ in range(PROFILE_SAMPLES):
                predictions = forward(model, postprocessor, images, sizes, profiled)
            torch.cuda.synchronize()
        checks['profiled_predictions'] = compare(
            {key: reference[key] for key in wide.PREDICTIONS},
            {key: predictions[key].detach().cpu() for key in wide.PREDICTIONS})
        kernels = profiler_rows(profile)
        del profile
        profiled.mode = 'count'
        with wide.capture_evidence(model) as evidence:
            predictions = model(images)
        checks['profiler_restoration'] = compare(reference, snapshot(entry, predictions, evidence))
    after, final = bare_measure(entry, model, postprocessor, spec, images, sizes)
    checks['after_restoration'] = compare(reference, final)
    first = before['events']['forward']['median_ms']
    last = after['events']['forward']['median_ms']
    return dict(**metadata, passed=all(item['exact'] for check in checks.values() for item in check.values()),
        exactness=checks, bare_before=before, bare_after=after, events=events, profiler=kernels,
        event_network_partition=event_partition(events), execution=execution,
        bare_forward_bracket_drift_pct=100 * (last / first - 1),
        event_forward_vs_bare_midpoint_pct=100 * (events['forward']['median_ms'] / ((first + last) / 2) - 1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError('Refusing to replace a report')
    base = wide.archive.read_spec(args.model_spec)
    if Path(base['source']) != ROOT:
        raise ValueError('Run from the isolated frozen source')
    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if (checkpoint.get('arm'), checkpoint.get('seed'), checkpoint.get('completed_epochs')) != ('wide', 0, 1):
        raise ValueError('Expected selected wide seed0 epoch1 raw weights')
    spec = paired_model_spec(base, checkpoint_path, checkpoint)
    del checkpoint
    entry = wide.stage1.benchmark_entry()
    model, postprocessor, loaded = wide.stage1.prepare(entry, spec)
    model.float().requires_grad_(False)
    before_methods = methods_stamp(model)
    head_class = type(model.refiner.heads[0])
    original_forward = head_class.forward
    _, loader = wide.validation_loader(spec, batch_size=1, workers=0)
    rows = []
    with torch.inference_mode(), torch.autocast('cuda', enabled=False):
        for index in (0, len(loader.dataset) - 1):
            images, targets = loader.collate_fn([loader.dataset[index]])
            if images.shape != (1, 3, 640, 640):
                raise ValueError('Expected native batch1 640x640 input')
            metadata = dict(validation_index=index, image_id=int(targets[0]['image_id']))
            row = measured_image(entry, model, postprocessor, spec, images.cuda(),
                                 targets[0]['orig_size'][None].cuda(), metadata)
            rows.append(row)
            print(json.dumps(dict(**metadata, passed=row['passed'],
                bracket_drift_pct=row['bare_forward_bracket_drift_pct'],
                network=row['event_network_partition'])), flush=True)
    restored = methods_stamp(model) == before_methods and head_class.forward is original_forward
    result = dict(passed=loaded['strict_load'] and restored and all(row['passed'] for row in rows),
        methods_restored=restored, loaded=loaded, model_spec=spec, environment=wide.stage1.environment(),
        images=rows, protocol=dict(images=2, warmup=WARMUP, samples=SAMPLES,
        profiler_samples=PROFILE_SAMPLES, precision='fp32', step_px=2, chunk=128,
        cache='shared_evidence + support/zero + G5ScalarValidationCache',
        ast='Only with-markers added; stripping them recovers exactly the original AST',
        timing='Separate bare-before, events, profiler, bare-after phases; no profiler during CUDA-event timing',
        network='Disjoint backbone, encoder, C frontend, G5 heads, decoder minus nested C/G5, forward remainder',
        host='Profiler host intervals include dispatch, runtime calls, synchronization and profiler overhead; not CPU compute',
        device='Sum descendant device activities once, including Memcpy/Memset; compute_kernel_ms excludes named memory activities; parent rows overlap child rows',
        gaps='CUDA event minus kernel time is not CPU compute; profiler and events are separate passes'))
    wide.archive.write_json(output, result)
    print(json.dumps(dict(output=str(output), passed=result['passed'])), flush=True)
    if not result['passed']:
        raise RuntimeError('Profile failed exactness or restoration checks')


if __name__ == '__main__':
    main()
