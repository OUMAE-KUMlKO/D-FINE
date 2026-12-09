#!/usr/bin/env python3
"""Reproduce an archived shared-G5 EMA model using only its frozen source."""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import sys

import torch

METRIC_NAMES = ('AP', 'AP50', 'AP75', 'APs', 'APm', 'APl',
                'AR1', 'AR10', 'AR100', 'ARs', 'ARm', 'ARl')
METRIC_TOLERANCE = 1e-6


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def compare_metrics(actual, expected):
    for label, values in (('actual', actual), ('expected', expected)):
        if len(values) != 12 or not all(math.isfinite(value) for value in values):
            raise ValueError(f'Expected twelve finite {label} metrics')
    difference = max(abs(first - second) for first, second in zip(actual, expected))
    return dict(passed=difference <= METRIC_TOLERANCE, metrics=list(actual),
        expected_metrics=list(expected), max_abs_diff=difference,
        metric_tolerance=METRIC_TOLERANCE, metric_units='normalized',
        points=dict(zip(METRIC_NAMES, [100 * value for value in actual])))


def read_spec(path):
    path = Path(path).resolve()
    spec = json.loads(path.read_text())
    if spec.get('cache_mode') != 'shared_evidence' or spec.get('component') != 'ema.module':
        raise ValueError('Archive evaluation requires shared_evidence and the explicit ema.module component')
    compare_metrics(spec['expected_metrics'], spec['expected_metrics'])
    source = Path(spec['source'])
    if not source.is_absolute():
        source = path.parent / source
    source = source.resolve()
    if not source.is_dir():
        raise ValueError(f'Missing frozen source directory: {source}')
    spec['source'] = str(source)
    # The benchmark loader changes cwd. Resolve paths before invoking it.
    for key in ('config', 'checkpoint'):
        value = Path(spec[key])
        spec[key] = str((value if value.is_absolute() else source / value).resolve())
    return spec


def frozen_module(name, source):
    module = importlib.import_module(name)
    if not Path(module.__file__).resolve().is_relative_to(source):
        raise RuntimeError(f'Imported {name} outside the selected frozen source')
    return module


@torch.no_grad()
def run_evaluation(args):
    output = Path(args.output_dir).resolve()
    spec = read_spec(args.model_spec)
    source = Path(spec['source'])
    # No model, dataset, installer or other tools module is imported before this.
    sys.path.insert(0, str(source))
    loader_module = frozen_module('tools.benchmark_query_variants', source)
    model, postprocessor, loaded = loader_module.load_model(spec)
    YAMLConfig = frozen_module('src.core', source).YAMLConfig
    dist_utils = frozen_module('src.misc.dist_utils', source)
    evaluate = frozen_module('src.solver.det_engine', source).evaluate
    G5CacheDiagnostic = frozen_module('tools.g5_cache_diagnostic', source).G5CacheDiagnostic
    check_execution = frozen_module('tools.evaluate_g5_cache_diagnostic', source).check_execution
    dist_utils.setup_distributed(seed=0)
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Archive evaluation requires exactly eight GPU ranks')
        device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
        model = model.float().to(device).eval().requires_grad_(False)
        postprocessor = postprocessor.to(device).eval()
        cfg = YAMLConfig(spec['config'])
        if (cfg.yaml_cfg['val_dataloader']['total_batch_size'] != 32
                or cfg.yaml_cfg['evaluator']['type'] != 'CocoEvaluator'):
            raise ValueError('Expected native COCO evaluation with validation total batch size 32')
        criterion = cfg.criterion.to(device).eval()
        loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(loader.dataset) != 548 or loader.batch_size != 4 or loader.drop_last:
            raise ValueError('Expected all 548 validation images and batch size 4 on each rank')
        evaluator = cfg.evaluator
        epoch = loaded.get('checkpoint_metadata', {}).get('epoch', -1)
        with G5CacheDiagnostic(model, 'shared_evidence') as diagnostic, torch.autocast('cuda', enabled=False):
            metrics, _ = evaluate(model, criterion, postprocessor, loader, evaluator,
                                  device, epoch=epoch, use_wandb=False)
        execution = diagnostic.report()
        check_execution(execution, 'shared_evidence')
        values = [float(value) for value in metrics['coco_eval_bbox']]
        report = compare_metrics(values, spec['expected_metrics'])
        report.update(model_spec=spec, loaded=loaded, execution=execution,
            cache_mode='shared_evidence', component='ema.module', source=str(source),
            precision='FP32_no_autocast', images=548, world_size=8,
            validation_total_batch_size=32, parameters_require_grad=False,
            six_g5_scoring_heads_preserved=True, cache_lifetime='one_model_forward', trained=False)
        if dist_utils.is_main_process():
            write_json(output / 'metrics.json', report)
            print(json.dumps(dict(passed=report['passed'], metric_points=[100 * value for value in values],
                                  max_abs_diff=report['max_abs_diff'])), flush=True)
        if not report['passed']:
            raise RuntimeError(f'Archived shared-G5 metric reproduction failed: {report["max_abs_diff"]} > {METRIC_TOLERANCE}')
    except BaseException:
        failed = True
        raise
    finally:
        if failed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        else:
            dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    args.model_spec = str(Path(args.model_spec).resolve())
    args.output_dir = str(Path(args.output_dir).resolve())
    try:
        run_evaluation(args)
    except BaseException as error:
        write_json(Path(args.output_dir) / f'failure_rank{os.environ.get("RANK", "0")}.json',
                   dict(passed=False, error=repr(error)))
        raise


if __name__ == '__main__':
    main()
