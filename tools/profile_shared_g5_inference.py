#!/usr/bin/env python3
"""Short shared-G5 profiling, chunk equivalence checks, and isolated FP32 timing."""
import argparse
from contextlib import contextmanager
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


CHUNKS = (32, 64, 128, 300)


def benchmark_entry():
    spec = importlib.util.spec_from_file_location(
        '_shared_g5_benchmark', Path(__file__).with_name('benchmark_query_variants.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def query_chunks(model, size):
    heads = list(model.refiner.heads)
    if size not in CHUNKS or len(heads) != 6:
        raise ValueError('Expected one of32/64/128/300 and six G5 heads')
    previous = [head.query_chunk_size for head in heads]
    try:
        for head in heads:
            head.query_chunk_size = size
        yield
    finally:
        for head, original in zip(heads, previous):
            head.query_chunk_size = original


def compare_outputs(reference, candidate):
    result = {}
    for name, atol in (('pred_boxes', 1e-5), ('pred_logits', 1e-4)):
        left, right = reference[name], candidate[name]
        if left.shape != right.shape:
            raise ValueError(f'{name} shape changed')
        finite = bool(torch.isfinite(left).all() and torch.isfinite(right).all())
        result[name] = dict(finite=finite, exact=torch.equal(left, right),
            max_abs=float((left-right).abs().max()) if finite else None,
            close=finite and torch.allclose(left, right, atol=atol, rtol=1e-5),
            atol=atol, rtol=1e-5)
    result['passed'] = all(row['close'] for row in result.values())
    return result


@contextmanager
def logical_ranges(model):
    modules = [('backbone', model.backbone), ('encoder', model.encoder),
               ('C_frontend', model.frontend), ('decoder', model.decoder)]
    modules += [(f'G5/layer_{index}', head) for index, head in enumerate(model.refiner.heads)]
    modules += [('G5/layer_0/strip_encoder', model.refiner.heads[0].strip_encoder),
                ('G5/layer_0/edge_fusion', model.refiner.heads[0].edge_fusion)]
    targets = [(module, 'forward', name) for name, module in modules]
    targets += [(head, 'zero_loss', f'G5/layer_{index}/zero_loss')
                for index, head in enumerate(model.refiner.heads)]
    head_module = sys.modules[type(model.refiner.heads[0]).__module__]
    for name in ('strip_probability_head', 'pred_strip_head', 'dfine_decoder', 'dfine_utils'):
        module = importlib.import_module(head_module.__package__+'.'+name)
        if hasattr(module, 'weighting_function'):
            targets.append((module, 'weighting_function', f'support/{name}'))
    restores = []
    try:
        for owner, attribute, name in targets:
            existed, previous = attribute in vars(owner), vars(owner).get(attribute)
            original = getattr(owner, attribute)

            def wrapped(*args, _original=original, _name=name, **kwargs):
                with torch.profiler.record_function('shared/'+_name):
                    return _original(*args, **kwargs)

            setattr(owner, attribute, wrapped)
            restores.append((owner, attribute, existed, previous))
        yield
    finally:
        for owner, attribute, existed, previous in reversed(restores):
            if existed:
                setattr(owner, attribute, previous)
            else:
                delattr(owner, attribute)


def environment():
    properties = torch.cuda.get_device_properties(0)
    return dict(torch=torch.__version__, cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), gpu=properties.name,
        logical_device=0, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        host=os.environ.get('SLURMD_NODENAME', os.uname().nodename),
        slurm_job_id=os.environ.get('SLURM_JOB_ID'), cpu_threads=torch.get_num_threads(),
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        tf32_cudnn=torch.backends.cudnn.allow_tf32,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic)


def prepare(entry, spec):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    torch.cuda.set_device(0)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    model, postprocessor, loaded = entry.load_model(spec)
    if any(head.query_chunk_size != 32 for head in model.refiner.heads):
        raise ValueError('The archived baseline must use chunk32')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    return model.cuda().eval(), postprocessor.cuda().eval(), loaded


def checked_counts(entry, diagnostic, forwards, chunk):
    report = diagnostic.report()
    entry.validate_shared_counts(report, forwards, math.ceil(300/chunk))
    return dict(validated=True, checkpoint_encoding=False, **report)


def run_compare(entry, spec):
    model, _, loaded = prepare(entry, spec)
    from src.core import YAMLConfig
    config = Path(spec['config'])
    if not config.is_absolute():
        config = Path(spec['source'])/config
    cfg = YAMLConfig(str(config))
    val = cfg.yaml_cfg['val_dataloader']
    val.pop('batch_size', None)
    val.update(total_batch_size=1, num_workers=0, shuffle=False, drop_last=False)
    loader = cfg.val_dataloader
    rows = []
    with torch.inference_mode():
        for images, targets in itertools.islice(loader, 4):
            if images.shape != (1, 3, 640, 640):
                raise ValueError('Expected native validation preprocessing at640x640')
            images = images.cuda()
            cases, reference = {}, None
            for chunk in CHUNKS:
                with query_chunks(model, chunk), entry.cache_context(model, spec) as diagnostic:
                    output = model(images)
                    entry.validate_predictions(output)
                    predictions = {key: output[key].detach().cpu().clone()
                                   for key in ('pred_boxes', 'pred_logits')}
                    del output
                counts = checked_counts(entry, diagnostic, 1, chunk)
                if reference is None:
                    reference = predictions
                cases[str(chunk)] = dict(comparison=compare_outputs(reference, predictions),
                                        cache_diagnostic=counts)
            rows.append(dict(image_id=int(targets[0]['image_id'].item()),
                image_path=targets[0].get('image_path'), chunks=cases))
    if len(rows) != 4:
        raise ValueError('Validation dataset must provide four images')
    return dict(passed=all(case['comparison']['passed'] for row in rows
                          for case in row['chunks'].values()),
        phase='compare', loaded=loaded, environment=environment(), model_spec=spec,
        protocol=dict(precision='fp32', batch_size=1, input_shape=[1, 3, 640, 640],
            images='first4 validation images in native dataset order and preprocessing',
            reference_chunk=32, chunks=list(CHUNKS), gradient_enabled=False,
            eval=True, cache_mode='shared_evidence', accuracy_evaluated=False),
        images=rows, chunk_restored=all(head.query_chunk_size == 32 for head in model.refiner.heads))


def run_profile(entry, spec, output):
    model, postprocessor, loaded = prepare(entry, spec)
    generator = torch.Generator(device='cuda:0').manual_seed(0)
    images = torch.rand(1, 3, 640, 640, device='cuda:0', generator=generator)
    sizes = torch.tensor([[640, 640]], device='cuda:0', dtype=torch.long)
    with torch.inference_mode(), query_chunks(model, 32), entry.cache_context(model, spec) as diagnostic:
        for _ in range(10):
            prediction = model(images)
            detections = postprocessor(prediction, sizes)
            del prediction, detections
        torch.cuda.synchronize()
        with logical_ranges(model), torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True, profile_memory=True, with_stack=False) as profiler:
            for _ in range(5):
                with torch.profiler.record_function('shared/forward'):
                    prediction = model(images)
                with torch.profiler.record_function('shared/postprocessor'):
                    detections = postprocessor(prediction, sizes)
                del prediction, detections
                profiler.step()
            torch.cuda.synchronize()
    counts = checked_counts(entry, diagnostic, 15, 32)
    trace = output.with_suffix('.trace.json')
    profiler.export_chrome_trace(str(trace))
    events = list(profiler.key_averages())

    def summarize(event):
        return dict(name=event.key, calls=event.count,
            self_cpu_ms=event.self_cpu_time_total/1000, cpu_total_ms=event.cpu_time_total/1000,
            self_cuda_ms=event.self_cuda_time_total/1000, cuda_total_ms=event.cuda_time_total/1000,
            self_cpu_memory_bytes=event.self_cpu_memory_usage,
            self_cuda_memory_bytes=event.self_cuda_memory_usage)

    return dict(passed=True, phase='profile', loaded=loaded, model_spec=spec,
        environment=environment(), cache_diagnostic=counts, trace=str(trace),
        protocol=dict(chunk_size=32, precision='fp32', batch_size=1, input_shape=[1, 3, 640, 640],
            warmup=10, profiled_iterations=5, record_shapes=True, profile_memory=True,
            timing_is_benchmark=False, note='Profiler overhead included; nested inclusive totals are not additive'),
        top_cpu=[summarize(event) for event in sorted(events,
            key=lambda event: event.self_cpu_time_total, reverse=True)[:30]],
        top_cuda=[summarize(event) for event in sorted(events,
            key=lambda event: event.self_cuda_time_total, reverse=True)[:30]],
        logical_ranges=[summarize(event) for event in events if event.key.startswith('shared/')])


def run_benchmark(entry, args):
    # Keep the established timing implementation and its cache-count checks intact.
    original_load = entry.load_model
    active_chunks = None

    def load_with_chunks(spec):
        nonlocal active_chunks
        model, postprocessor, loaded = original_load(spec)
        if any(head.query_chunk_size != 32 for head in model.refiner.heads):
            raise ValueError('The archived baseline must use chunk32')
        active_chunks = query_chunks(model, args.chunk_size)
        active_chunks.__enter__()
        return model, postprocessor, loaded

    entry.load_model = load_with_chunks
    try:
        entry.run(SimpleNamespace(model_spec=args.model_spec, output=args.output,
            precision='fp32', warmup=30, iterations=100, repeats=3))
    finally:
        entry.load_model = original_load
        if active_chunks is not None:
            active_chunks.__exit__(None, None, None)
    output = Path(args.output)
    report = json.loads(output.read_text())
    report.update(phase='benchmark', chunk_size=args.chunk_size, chunk_restored=True)
    return report


def main(args):
    args.model_spec = str(Path(args.model_spec).resolve())
    args.output = str(Path(args.output).resolve())
    output = Path(args.output)
    if output.exists():
        raise ValueError('Refusing to replace an existing phase result')
    output.parent.mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(args.model_spec).read_text())
    if spec.get('cache_mode') != 'shared_evidence':
        raise ValueError('This runner requires the archived shared_evidence model')
    entry = benchmark_entry()
    if args.phase == 'compare':
        report = run_compare(entry, spec)
    elif args.phase == 'profile':
        report = run_profile(entry, spec, output)
    else:
        report = run_benchmark(entry, args)
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(phase=args.phase, passed=report['passed'], output=str(output))), flush=True)
    if not report['passed']:
        raise RuntimeError('Chunk equivalence check failed; see the saved comparison')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('profile', 'compare', 'benchmark'), required=True)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--chunk-size', type=int, choices=CHUNKS, default=32)
    arguments = parser.parse_args()
    try:
        main(arguments)
    except BaseException as error:
        failure = Path(arguments.output).resolve().with_suffix('.failure.json')
        failure.parent.mkdir(parents=True, exist_ok=True)
        failure.write_text(json.dumps(dict(passed=False, phase=arguments.phase, error=repr(error)), indent=2)+'\n')
        raise
