#!/usr/bin/env python3
"""Validate, time, and evaluate isolated shared-G5 inference cache candidates."""
import argparse
from contextlib import contextmanager, nullcontext
import itertools
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import evaluate_shared_g5_archive as archive
from tools import profile_shared_g5_inference as stage1

MODES = ('baseline', 'support', 'zero', 'both')
CASES = tuple((mode, 32) for mode in MODES) + (('both', 300),)


def state_stamp(model):
    """Observe identities and in-place versions without copying model state."""
    return tuple((kind, name, id(value), value._version, str(value.device),
                  value.dtype, tuple(value.shape), value.requires_grad)
                 for kind, values in (('parameter', model.named_parameters()),
                                      ('buffer', model.named_buffers()))
                 for name, value in values)


def compare_tree(reference, candidate):
    """Compare complete nested returns, retaining equal NaNs and exact masks."""
    leaves = {}

    def visit(left, right, path):
        if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
            compatible = left.shape == right.shape and left.dtype == right.dtype
            floating = left.is_floating_point() or left.is_complex()
            atol = 1e-5 if ('box' in path or 'position' in path) else 1e-4
            exact = close = False
            maximum = None
            if compatible:
                if floating:
                    exact = bool(torch.allclose(left, right, atol=0, rtol=0, equal_nan=True))
                    close = bool(torch.allclose(left, right, atol=atol, rtol=1e-5, equal_nan=True))
                    finite = torch.isfinite(left) & torch.isfinite(right)
                    maximum = float((left[finite] - right[finite]).abs().max()) if finite.any() else 0.
                else:
                    exact = close = torch.equal(left, right)
                    maximum = 0. if exact else None
            leaves[path] = dict(exact=exact, close=close, max_abs=maximum,
                shape=list(left.shape), dtype=str(left.dtype),
                atol=atol if floating else 0., rtol=1e-5 if floating else 0.)
        elif isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys():
            for key in left:
                visit(left[key], right[key], f'{path}.{key}')
        elif type(left) is type(right) and isinstance(left, (tuple, list)) and len(left) == len(right):
            for index, (first, second) in enumerate(zip(left, right)):
                visit(first, second, f'{path}[{index}]')
        else:
            equal = (type(left) is type(right) and not isinstance(left, (torch.Tensor, dict, list, tuple))
                     and (left == right or (isinstance(left, float) and math.isnan(left) and math.isnan(right))))
            leaves[path] = dict(exact=bool(equal), close=bool(equal), max_abs=None)

    visit(reference, candidate, '$')
    return dict(exact=all(row['exact'] for row in leaves.values()),
                close=all(row['close'] for row in leaves.values()), leaves=leaves)


def select_fastest(cases):
    accepted = [case for case in cases if case['passed'] and case['comparison_passed']
                and math.isfinite(case['mean_ms']) and case['mean_ms'] > 0]
    if not accepted:
        raise ValueError('No successfully validated timing candidate')
    return min(accepted, key=lambda case: (case['mean_ms'], case['mode'] != 'baseline'))


def fastpath_effective(report, mode, forwards, benchmark=False):
    if mode == 'baseline':
        return report is None
    if report is None or report['forwards'] != forwards:
        return False
    if mode in ('support', 'both') and report['support']['cache_hits'] <= 0:
        return False
    if benchmark and mode in ('zero', 'both'):
        expected = dict(calls=6 * forwards, builds=6, cache_hits=6 * (forwards - 1), bypasses=0)
        if any(report['zero'][key] != value for key, value in expected.items()):
            return False
    return True


def snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: snapshot(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(snapshot(item) for item in value)
    return value


@contextmanager
def capture_heads(model):
    captured, handles = {}, []
    try:
        for index, head in enumerate(model.refiner.heads):
            def capture(module, args, output, _index=index):
                if _index in captured or not isinstance(output, dict):
                    raise ValueError('Expected exactly one complete dictionary per G5 head')
                captured[_index] = snapshot(output)
            handles.append(head.register_forward_hook(capture))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def fastpath_context(model, mode):
    if mode == 'baseline':
        return nullcontext()
    from tools.shared_g5_inference_fastpath import SharedG5InferenceFastpath
    return SharedG5InferenceFastpath(model, cache_support=mode in ('support', 'both'),
                                   cache_zero=mode in ('zero', 'both'))


def restoration_stamp(model):
    heads = list(model.refiner.heads)
    modules = list(model.modules())
    package = type(heads[0]).__module__.rsplit('.', 1)[0]
    # Both diagnostics install temporary instance methods and module-level helpers.
    global_functions = tuple((name, key, value) for name, module in list(sys.modules.items())
        if name.startswith(package + '.') for key, value in vars(module).items()
        if key in ('weighting_function', 'encode_distribution_candidates'))
    return (tuple((id(module), vars(module).get('forward'), vars(module).get('zero_loss'))
                  for module in modules), tuple(head.query_chunk_size for head in heads), global_functions)


def run_compare(entry, spec):
    model, _, loaded = stage1.prepare(entry, spec)
    from src.core import YAMLConfig
    cfg = YAMLConfig(spec['config'])
    val = cfg.yaml_cfg['val_dataloader']
    val.pop('batch_size', None)
    val.update(total_batch_size=1, num_workers=0, shuffle=False, drop_last=False)
    rows = []
    original_state = state_stamp(model)
    original_context = restoration_stamp(model)
    with torch.inference_mode():
        for images, targets in itertools.islice(cfg.val_dataloader, 4):
            if images.shape != (1, 3, 640, 640):
                raise ValueError('Expected native batch1 640x640 validation preprocessing')
            images = images.cuda()
            reference, cases = None, {}
            for mode, chunk in CASES:
                with stage1.query_chunks(model, chunk), entry.cache_context(model, spec) as diagnostic, \
                        fastpath_context(model, mode) as fastpath, capture_heads(model) as heads:
                    output = model(images)
                    entry.validate_predictions(output)
                    captured = dict(final=snapshot(output), heads=heads)
                    del output
                if set(heads) != set(range(6)):
                    raise ValueError('All six G5 heads must be captured')
                if reference is None:
                    reference = captured
                comparison = compare_tree(reference, captured)
                state_unchanged = state_stamp(model) == original_state
                restored = restoration_stamp(model) == original_context
                fastpath_report = fastpath.report() if fastpath else None
                effective = fastpath_effective(fastpath_report, mode, 1)
                rule = 'exact' if chunk == 32 else 'close'
                cases[f'{mode}_{chunk}'] = dict(mode=mode, chunk_size=chunk,
                    passed=comparison[rule] and state_unchanged and restored and effective,
                    acceptance=rule, comparison=comparison, state_unchanged=state_unchanged,
                    context_restored=restored, fastpath=fastpath_report, fastpath_effective=effective,
                    cache_diagnostic=stage1.checked_counts(entry, diagnostic, 1, chunk))
            rows.append(dict(image_id=int(targets[0]['image_id'].item()), cases=cases))
    if len(rows) != 4:
        raise ValueError('Expected four actual validation images')
    accepted = {f'{mode}_{chunk}': all(row['cases'][f'{mode}_{chunk}']['passed'] for row in rows)
                for mode, chunk in CASES}
    return dict(passed=all(accepted.values()), phase='compare', loaded=loaded,
        environment=stage1.environment(), model_spec=spec, comparison_passed=accepted,
        protocol=dict(precision='fp32', batch_size=1, image_count=4, reference='baseline_32',
            input='first four validation images, native preprocessing',
            heads='complete return dictionaries of all six heads',
            exact_equal_nan=True, final_boxes_atol=1e-5, final_logits_atol=1e-4,
            other_float_atol=1e-4, positions_atol=1e-5, rtol=1e-5, masks='exact',
            accuracy_evaluated=False), images=rows)


def run_benchmark(entry, args):
    original_load, original_cache = entry.load_model, entry.cache_context
    active_chunks, fastpaths, model_ref = None, [], None
    initial_state = initial_context = None

    def load_with_chunks(spec):
        nonlocal active_chunks, model_ref
        model, postprocessor, loaded = original_load(spec)
        if any(head.query_chunk_size != 32 for head in model.refiner.heads):
            raise ValueError('Archived baseline must use chunk32')
        model_ref = model
        active_chunks = stage1.query_chunks(model, args.chunk_size)
        active_chunks.__enter__()
        return model, postprocessor, loaded

    @contextmanager
    def cache_with_fastpath(model, spec):
        nonlocal initial_state, initial_context
        initial_state, initial_context = state_stamp(model), restoration_stamp(model)
        with original_cache(model, spec) as diagnostic, fastpath_context(model, args.mode) as fastpath:
            fastpaths.append(fastpath)
            yield diagnostic

    entry.load_model, entry.cache_context = load_with_chunks, cache_with_fastpath
    try:
        entry.run(SimpleNamespace(model_spec=args.model_spec, output=args.output,
            precision='fp32', warmup=30, iterations=100, repeats=3))
        state_unchanged = state_stamp(model_ref) == initial_state
        context_restored = restoration_stamp(model_ref) == initial_context
    finally:
        entry.load_model, entry.cache_context = original_load, original_cache
        if active_chunks is not None:
            active_chunks.__exit__(None, None, None)
    chunk_restored = all(head.query_chunk_size == 32 for head in model_ref.refiner.heads)
    report = json.loads(Path(args.output).read_text())
    report.update(phase='benchmark', mode=args.mode, chunk_size=args.chunk_size,
        state_unchanged=state_unchanged, context_restored=context_restored,
        chunk_restored=chunk_restored, fastpath=fastpaths[0].report() if fastpaths[0] else None)
    report['fastpath_effective'] = fastpath_effective(report['fastpath'], args.mode, 331, benchmark=True)
    report['passed'] = (report['passed'] and state_unchanged and context_restored
                        and chunk_restored and report['fastpath_effective'])
    return report


@torch.no_grad()
def run_evaluation(args, spec):
    source = Path(spec['source'])
    loader_module = archive.frozen_module('tools.benchmark_query_variants', source)
    model, postprocessor, loaded = loader_module.load_model(spec)
    YAMLConfig = archive.frozen_module('src.core', source).YAMLConfig
    dist_utils = archive.frozen_module('src.misc.dist_utils', source)
    evaluate = archive.frozen_module('src.solver.det_engine', source).evaluate
    G5CacheDiagnostic = archive.frozen_module('tools.g5_cache_diagnostic', source).G5CacheDiagnostic
    check_execution = archive.frozen_module('tools.evaluate_g5_cache_diagnostic', source).check_execution
    dist_utils.setup_distributed(seed=0)
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Final acceptance requires exactly eight GPU ranks')
        device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
        model = model.float().to(device).eval().requires_grad_(False)
        postprocessor = postprocessor.to(device).eval()
        cfg = YAMLConfig(spec['config'])
        if (cfg.yaml_cfg['val_dataloader']['total_batch_size'] != 32
                or cfg.yaml_cfg['evaluator']['type'] != 'CocoEvaluator'):
            raise ValueError('Expected native COCO evaluation with total validation batch size32')
        criterion = cfg.criterion.to(device).eval()
        loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(loader.dataset) != 548 or loader.batch_size != 4 or loader.drop_last:
            raise ValueError('Expected548 validation images and batch size4 per GPU rank')
        evaluator = cfg.evaluator
        epoch = loaded.get('checkpoint_metadata', {}).get('epoch', -1)
        before, context_before = state_stamp(model), restoration_stamp(model)
        with stage1.query_chunks(model, args.chunk_size), G5CacheDiagnostic(model, 'shared_evidence') as diagnostic, \
                fastpath_context(model, args.mode) as fastpath, torch.autocast('cuda', enabled=False):
            metrics, _ = evaluate(model, criterion, postprocessor, loader, evaluator,
                                  device, epoch=epoch, use_wandb=False)
        execution = diagnostic.report()
        check_execution(execution, 'shared_evidence')
        local_checks = dict(rank=dist_utils.get_rank(), state_unchanged=state_stamp(model) == before,
                            context_restored=restoration_stamp(model) == context_before,
                            execution=execution, fastpath=fastpath.report() if fastpath else None)
        rank_checks = [None] * 8
        torch.distributed.all_gather_object(rank_checks, local_checks)
        actual = [float(value) for value in metrics['coco_eval_bbox']]
        report = archive.compare_metrics(actual, spec['expected_metrics'])
        report['metric_differences'] = dict(zip(archive.METRIC_NAMES,
            [value - expected for value, expected in zip(actual, spec['expected_metrics'])]))
        report.update(phase='evaluate', mode=args.mode, chunk_size=args.chunk_size,
            model_spec=spec, loaded=loaded, rank_checks=rank_checks,
            precision='FP32_no_autocast', images=548, world_size=8,
            validation_total_batch_size=32, parameters_require_grad=False,
            six_g5_scoring_heads_preserved=True, trained=False)
        report['passed'] = report['passed'] and all(
            check['state_unchanged'] and check['context_restored'] for check in rank_checks)
        if dist_utils.is_main_process():
            archive.write_json(Path(args.output), report)
            print(json.dumps(dict(phase='evaluate', passed=report['passed'],
                max_abs_diff=report['max_abs_diff'], AP_points=100 * actual[0])), flush=True)
        if not report['passed']:
            raise RuntimeError('Final metric/state acceptance failed; actual differences are saved')
    except BaseException:
        failed = True
        raise
    finally:
        if failed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        else:
            dist_utils.cleanup()


def main(args):
    args.model_spec = str(Path(args.model_spec).resolve())
    args.output = str(Path(args.output).resolve())
    output = Path(args.output)
    if output.exists():
        raise ValueError('Refusing to overwrite an existing stage2 result')
    spec = archive.read_spec(args.model_spec)
    if Path(spec['source']) != ROOT:
        raise ValueError('Execute the runner from the selected frozen source')
    if args.phase == 'evaluate':
        run_evaluation(args, spec)
        return
    entry = stage1.benchmark_entry()
    report = run_compare(entry, spec) if args.phase == 'compare' else run_benchmark(entry, args)
    archive.write_json(output, report)
    print(json.dumps(dict(phase=args.phase, passed=report['passed'], output=str(output))), flush=True)
    # Failed compare candidates remain recorded and are excluded by selection.
    if args.phase == 'benchmark' and not report['passed']:
        raise RuntimeError('Benchmark state, context restoration, or cache effectiveness check failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('compare', 'benchmark', 'evaluate'), required=True)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=MODES, default='baseline')
    parser.add_argument('--chunk-size', type=int, choices=stage1.CHUNKS, default=32)
    arguments = parser.parse_args()
    try:
        main(arguments)
    except BaseException as error:
        suffix = f'.failure_rank{os.environ.get("RANK", "0")}.json'
        archive.write_json(Path(arguments.output).resolve().with_suffix(suffix),
            dict(passed=False, phase=arguments.phase, error=repr(error)))
        raise
