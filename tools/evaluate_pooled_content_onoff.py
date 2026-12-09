#!/usr/bin/env python3
"""Evaluate epoch88 EMA with only its additional pooled content head disabled."""
import argparse
import math
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
METRIC_TOLERANCE = 1e-8
METRIC_NAMES = ('AP', 'AP50', 'AP75', 'APs', 'APm', 'APl',
                'AR1', 'AR10', 'AR100', 'ARs', 'ARm', 'ARl')


def checkpoint_ema(checkpoint):
    weights = checkpoint.get('ema', {}).get('module')
    metrics = checkpoint.get('metrics', {}).get('coco_eval_bbox')
    if (checkpoint.get('epoch') != 87 or checkpoint.get('completed_epochs') != 88
            or checkpoint.get('aggregation_order') != 'pooled'
            or not isinstance(weights, dict) or len(weights) != 1292
            or sum(key.startswith('boundary_content.head.') for key in weights) != 12
            or sum(key.startswith('boundary_content.point_head.') for key in weights) != 8
            or not isinstance(metrics, list) or len(metrics) != 12
            or not all(math.isfinite(value) for value in metrics)):
        raise ValueError('Expected full1292-tensor pooled epoch88 EMA with all12 reference metrics')
    return weights, metrics


def evaluate_onoff(model, evaluate_metrics, expected):
    bridge = model.boundary_content
    if not bridge.enabled or not bridge.point_enabled or bridge.point_head.aggregation_order != 'pooled':
        raise ValueError('Both content heads must start enabled in pooled mode')
    results = {}
    try:
        for label, enabled in (('on', True), ('off', False)):
            bridge.point_enabled = enabled
            values = evaluate_metrics()
            if not bridge.enabled or bridge.point_enabled != enabled:
                raise RuntimeError('Only the additional pooled head may change enable state')
            if len(values) != 12 or not all(math.isfinite(value) for value in values):
                raise RuntimeError('Expected all12 finite validation metrics')
            results[label] = values
            if label == 'on':
                deviation = max(abs(actual-reference) for actual, reference in zip(values, expected))
                if deviation > METRIC_TOLERANCE:
                    raise RuntimeError(f'EMA ON failed epoch88 metric reproduction: {deviation}')
    finally:
        bridge.point_enabled = True
    delta = [100*(on-off) for on, off in zip(results['on'], results['off'])]
    return dict(passed=True, on_metrics=results['on'], off_metrics=results['off'],
        on_minus_off_metric_points=delta,
        on_metric_points=dict(zip(METRIC_NAMES, [100*value for value in results['on']])),
        off_metric_points=dict(zip(METRIC_NAMES, [100*value for value in results['off']])),
        on_minus_off_points=dict(zip(METRIC_NAMES, delta)),
        expected_ema_metrics=expected, max_reproduction_deviation=deviation,
        metric_tolerance=METRIC_TOLERANCE)


@torch.no_grad()
def run(args):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate
    from tools.query_boundary_point_content import install_boundary_point_content
    from tools.train_boundary_query import write_json
    from tools.train_boundary_pooled_content_full120 import validate_full120_protocol
    from tools.train_query_boundary_content_full80 import cleanup

    dist_utils.setup_distributed(seed=0)
    output, failed = Path(args.output_dir), False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Expected exactly eight evaluation ranks')
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
        torch.distributed.barrier()
        cfg = YAMLConfig(args.config)
        validate_full120_protocol(cfg, 'sampling')
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        model = cfg.model
        bridge = install_boundary_point_content(model)
        bridge.point_head.aggregation_order = 'pooled'
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        weights, expected = checkpoint_ema(checkpoint)
        model.load_state_dict(weights, strict=True)
        if any(not torch.equal(value, weights[key]) for key, value in model.state_dict().items()):
            raise RuntimeError('EMA weights did not load exactly')
        del weights, checkpoint
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', dist_utils.get_rank())))
        model.float().to(device).eval().requires_grad_(False)
        criterion, postprocessor = cfg.criterion.to(device).eval(), cfg.postprocessor.to(device).eval()
        loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(loader.dataset) != 548:
            raise ValueError('Expected all548 validation images')
        evaluator = cfg.evaluator

        def evaluate_metrics():
            with torch.autocast(device_type='cuda', enabled=False):
                metrics, _ = evaluate(model, criterion, postprocessor, loader, evaluator,
                                      device, epoch=87, use_wandb=False)
            return metrics['coco_eval_bbox']

        report = evaluate_onoff(model, evaluate_metrics, expected)
        report.update(checkpoint=str(Path(args.checkpoint).resolve()), component='ema.module',
            epoch=87, completed_epochs=88, strict_load=True, state_tensors=1292,
            trained=False, precision='FP32_no_autocast', images_per_evaluation=548,
            only_additional_pooled_head_disabled=True, disabled_head_parameters=45312,
            original_content_head_enabled=True, original_content_head_parameters=75936,
            c_selection_unchanged=True, first_sampling_unchanged=True,
            original_six_g5_preserved=True, aggregation_order='pooled',
            model_definition_source=str(ROOT))
        if dist_utils.is_main_process():
            write_json(output/'summary.json', report)
        torch.distributed.barrier()
    except BaseException as error:
        failed = True
        output.mkdir(parents=True, exist_ok=True)
        write_json(output/f'failure_rank{dist_utils.get_rank()}.json', dict(passed=False, error=repr(error)))
        raise
    finally:
        cleanup(failed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    run(parser.parse_args())
