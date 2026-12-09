#!/usr/bin/env python3
"""Time one frozen D-FINE variant in an isolated process, without deployment rewrites."""
import argparse
from contextlib import nullcontext
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

import torch


def select_state(checkpoint, spec):
    cache_mode = spec.get('cache_mode')
    if (cache_mode not in (None, 'shared_evidence')
            or checkpoint.get('cache_mode') != cache_mode):
        raise ValueError('Checkpoint and inference cache mode must match explicitly')
    for key, expected in spec.get('expected_checkpoint_metadata', {}).items():
        if checkpoint.get(key) != expected:
            raise ValueError(f'Checkpoint {key} does not match the selected model')
    state = checkpoint
    for key in spec['component'].split('.'):
        if not isinstance(state, dict) or key not in state:
            raise ValueError(f'Missing explicitly selected component {spec["component"]}')
        state = state[key]
    if (not isinstance(state, dict) or len(state) != spec['expected_state_tensors']
            or not all(isinstance(value, torch.Tensor) for value in state.values())):
        raise ValueError('Selected component is not the expected complete model state')
    return state


def summarize_ms(values):
    if not values or not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError('Latency samples must be finite and positive')
    ordered = sorted(values)

    def percentile(fraction):
        position = (len(ordered)-1)*fraction
        lower, upper = math.floor(position), math.ceil(position)
        return ordered[lower]+(ordered[upper]-ordered[lower])*(position-lower)

    mean = statistics.fmean(values)
    return dict(samples=len(values), mean_ms=mean, p50_ms=percentile(.5),
        p90_ms=percentile(.9), min_ms=ordered[0], max_ms=ordered[-1],
        std_ms=statistics.pstdev(values), fps=1000./mean)


def validate_predictions(outputs):
    if not isinstance(outputs, dict):
        raise ValueError('Expected the native prediction dictionary')
    boxes, logits = outputs.get('pred_boxes'), outputs.get('pred_logits')
    if (not isinstance(boxes, torch.Tensor) or boxes.shape != (1, 300, 4)
            or not isinstance(logits, torch.Tensor) or logits.shape != (1, 300, 10)
            or not bool(torch.isfinite(boxes).all()) or not bool(torch.isfinite(logits).all())):
        raise ValueError('Expected finite batch1 predictions for300 queries and10 classes')


def validate_postprocessed(results):
    if not isinstance(results, list) or len(results) != 1:
        raise ValueError('Expected native batch1 postprocessor results')
    result = results[0]
    if (result['boxes'].shape != (300, 4) or result['scores'].shape != (300,)
            or result['labels'].shape != (300,)
            or not bool(torch.isfinite(result['boxes']).all())
            or not bool(torch.isfinite(result['scores']).all())
            or any(value.device.type != 'cuda' for value in result.values())):
        raise ValueError('Expected finite300 detections kept on the GPU')


def cache_context(model, spec):
    if spec.get('cache_mode') is None:
        return nullcontext()
    if spec['cache_mode'] != 'shared_evidence':
        raise ValueError('Only shared_evidence is supported for cached inference')
    module = importlib.import_module('tools.g5_cache_diagnostic')
    if not Path(module.__file__).resolve().is_relative_to(Path(spec['source']).resolve()):
        raise RuntimeError('Imported the G5 cache outside the selected frozen source')
    return module.G5CacheDiagnostic(model, 'shared_evidence', checkpoint_encoding=False)


def validate_shared_counts(report, forwards, chunks_per_forward):
    if (report.get('mode') != 'shared_evidence' or report.get('forwards') != forwards
            or len(report.get('layers', [])) != 6):
        raise ValueError('Shared cache must cover every forward and all six G5 layers')
    for index, layer in enumerate(report['layers']):
        first = index == 0
        expected = dict(head_calls=forwards, query_projection_calls=forwards,
            score_head_calls=forwards, grid_builds=forwards if first else 0,
            grid_cache_hits=0 if first else forwards,
            projection_calls=forwards if first else 0,
            projection_skips=0 if first else forwards,
            encode_calls=forwards if first else 0,
            evidence_cache_hits=0 if first else forwards,
            grid_sample_calls=forwards*chunks_per_forward if first else 0,
            strip_encoder_calls=forwards*chunks_per_forward if first else 0,
            edge_fusion_calls=forwards*chunks_per_forward if first else 0)
        for counter, count in expected.items():
            if layer.get(counter) != count:
                raise ValueError(f'G5 layer{index}: {counter}={layer.get(counter)}, expected{count}')


def load_model(spec):
    source = Path(spec['source']).resolve()
    if not source.is_dir():
        raise ValueError(f'Missing frozen source directory: {source}')
    if 'src' in sys.modules:
        raise RuntimeError('Use a separate Python process for each frozen model source')
    sys.path.insert(0, str(source))
    os.chdir(source)
    from src.core import YAMLConfig
    import src
    if not Path(src.__file__).resolve().is_relative_to(source):
        raise RuntimeError('Imported src outside the selected frozen source')
    for name in spec.get('register_modules', []):
        importlib.import_module(name)
    config = Path(spec['config'])
    if not config.is_absolute(): config = source/config
    cfg = YAMLConfig(str(config))
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    decoder = cfg.yaml_cfg['DFINETransformer']
    if (decoder['num_queries'] != 300 or decoder['num_layers'] != 6
            or list(cfg.yaml_cfg['eval_spatial_size']) != [640, 640]
            or cfg.yaml_cfg['num_classes'] != 10
            or cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0):
        raise ValueError('Expected the shared640/300-query/six-layer/10-class/DDF-off definition')
    model = cfg.model
    if type(model).__name__ != spec['expected_model_type']:
        raise ValueError('Model type differs from the selected architecture')
    hook = spec.get('install_hook')
    if hook:
        module, function = hook.split(':')
        hook_module = importlib.import_module(module)
        if not Path(hook_module.__file__).resolve().is_relative_to(source):
            raise RuntimeError('Imported the content installer outside the frozen source')
        getattr(hook_module, function)(model)
    checkpoint = torch.load(str(Path(spec['checkpoint']).resolve()),
                            map_location='cpu', weights_only=False)
    state = select_state(checkpoint, spec)
    model.load_state_dict(state, strict=True)
    if hasattr(model, 'boundary_content'):
        if (not model.boundary_content.enabled
                or not getattr(model, 'first_sampling_enabled', False)
                or hasattr(model.boundary_content, 'point_head')
                or sum(p.numel() for p in model.boundary_content.head.parameters()) != 75936):
            raise ValueError('Expected only the retained original75936-parameter content head')
    info = dict(model_type=type(model).__name__, strict_load=True,
        component=spec['component'], state_tensors=len(state),
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        checkpoint_metadata={key: checkpoint[key] for key in
            ('epoch', 'last_epoch', 'completed_epochs') if key in checkpoint},
        imported_src=str(Path(src.__file__).resolve()))
    del state, checkpoint
    return model.eval(), cfg.postprocessor.eval(), info


def time_precision(model, postprocessor, images, sizes, precision, warmup, iterations, repeats):
    rounds, forward_samples, total_samples = [], [], []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16,
                                               enabled=precision == 'fp16'):
        output = model(images)
        validate_predictions(output)
        processed = postprocessor(output, sizes)
        validate_postprocessed(processed)
        del output, processed
        for _ in range(warmup):
            output = model(images)
            processed = postprocessor(output, sizes)
            del output, processed
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for round_index in range(repeats):
            events = [(torch.cuda.Event(enable_timing=True),
                       torch.cuda.Event(enable_timing=True),
                       torch.cuda.Event(enable_timing=True)) for _ in range(iterations)]
            # Initialize event objects outside the measured block.
            for triple in events:
                for event in triple: event.record()
            torch.cuda.synchronize()
            started = time.perf_counter()
            for start, after_forward, after_postprocess in events:
                start.record()
                output = model(images)
                after_forward.record()
                processed = postprocessor(output, sizes)
                after_postprocess.record()
                del output, processed
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-started
            forward = [start.elapsed_time(end) for start, end, _ in events]
            total = [start.elapsed_time(end) for start, _, end in events]
            if any(all_time+1e-5 < network_time for network_time, all_time in zip(forward, total)):
                raise RuntimeError('Postprocessing interval cannot precede the forward interval')
            forward_samples.extend(forward)
            total_samples.extend(total)
            rounds.append(dict(round=round_index+1, forward=summarize_ms(forward),
                forward_and_postprocess=summarize_ms(total),
                block_wall_seconds=elapsed, block_wall_mean_ms=elapsed*1000/iterations,
                block_wall_fps=iterations/elapsed))
    return dict(precision=precision, finite_outputs=True, ordinary_queries=300,
        forward=summarize_ms(forward_samples), forward_and_postprocess=summarize_ms(total_samples),
        rounds=rounds, forward_samples_ms=forward_samples,
        forward_and_postprocess_samples_ms=total_samples,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        block_wall_mean_ms=statistics.fmean(row['block_wall_mean_ms'] for row in rounds))


def run(args):
    output = Path(args.output).resolve()
    if output.exists(): raise ValueError('Refusing to replace an existing benchmark result')
    spec = json.loads(Path(args.model_spec).read_text())
    if min(args.warmup, args.iterations, args.repeats) <= 0:
        raise ValueError('Warmup, iterations and repeats must be positive')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required for inference timing')
    torch.cuda.set_device(0)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    model, postprocessor, loaded = load_model(spec)
    # Apply the common policy after frozen imports so all cases use it.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    model, postprocessor = model.to('cuda:0'), postprocessor.to('cuda:0')
    # A separate generator keeps the identical synthetic image independent of model construction.
    generator = torch.Generator(device='cuda:0').manual_seed(0)
    images = torch.rand(1, 3, 640, 640, device='cuda:0', generator=generator)
    sizes = torch.tensor([[640, 640]], device='cuda:0', dtype=torch.long)
    properties = torch.cuda.get_device_properties(0)
    precisions = ('fp32', 'fp16') if args.precision == 'both' else (args.precision,)
    results = {}
    for precision in precisions:
        with cache_context(model, spec) as diagnostic:
            results[precision] = time_precision(model, postprocessor, images, sizes,
                precision, args.warmup, args.iterations, args.repeats)
        if diagnostic is not None:
            counts = diagnostic.report()
            validate_shared_counts(counts,
                forwards=1+args.warmup+args.iterations*args.repeats,
                chunks_per_forward=math.ceil(300/model.refiner.heads[0].query_chunk_size))
            results[precision]['cache_diagnostic'] = dict(validated=True, **counts,
                checkpoint_encoding=False, scope='preflight+warmup+timed forwards',
                imported_module=str(Path(sys.modules[type(diagnostic).__module__].__file__).resolve()))
        print(json.dumps(dict(label=spec['label'], precision=precision,
            forward=results[precision]['forward'],
            forward_and_postprocess=results[precision]['forward_and_postprocess'])), flush=True)
    report = dict(passed=True, model_spec=spec, loaded=loaded, results=results,
        environment=dict(torch=torch.__version__, cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(), gpu=properties.name,
            compute_capability=[properties.major, properties.minor],
            gpu_memory_bytes=properties.total_memory, logical_device=0,
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
            host=os.environ.get('SLURMD_NODENAME', os.uname().nodename),
            slurm_job_id=os.environ.get('SLURM_JOB_ID'), cpu_threads=torch.get_num_threads(),
            tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
            tf32_cudnn=torch.backends.cudnn.allow_tf32,
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic),
        protocol=dict(batch_size=1, input_shape=[1, 3, 640, 640], input='GPU-resident uniform random seed0',
            warmup=args.warmup, iterations_per_round=args.iterations, repeats=args.repeats,
            precision_order=list(precisions), inference_mode=True, backend='PyTorch eager research implementation',
            model_deploy_called=False, fusion=False, compilation=False, tensorRT=False,
            fp16='autocast float16; original checkpoint parameters retained',
            timers='CUDA events for forward and forward+native GPU postprocessor, same iteration',
            synchronization='Before/after each round; no explicit per-iteration host synchronize',
            excluded=['model loading', 'input creation', 'warmup', 'image I/O', 'CPU preprocessing', 'device-to-host result transfer'],
            fps_definition='1000 divided by mean CUDA-event milliseconds for batch1',
            accuracy_evaluated=False))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True, help='Single-model JSON specification file')
    parser.add_argument('--output', required=True)
    parser.add_argument('--precision', choices=('fp32', 'fp16', 'both'), default='both')
    parser.add_argument('--warmup', type=int, default=30)
    parser.add_argument('--iterations', type=int, default=100)
    parser.add_argument('--repeats', type=int, default=3)
    arguments = parser.parse_args()
    try:
        run(arguments)
    except BaseException as error:
        failure = Path(arguments.output).resolve().with_suffix('.failure.json')
        failure.parent.mkdir(parents=True, exist_ok=True)
        failure.write_text(json.dumps(dict(passed=False, error=repr(error)), indent=2)+'\n')
        raise
