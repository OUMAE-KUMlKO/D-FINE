#!/usr/bin/env python3
"""Evaluate trained point/pooled head weights with their computation order exchanged."""
import argparse
import math
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@torch.no_grad()
def reference_delta(head, inputs, native_order):
    actual_order = head.aggregation_order
    try:
        head.aggregation_order = native_order
        # Direct forward avoids recursively invoking the registered diagnostic hook.
        return head.forward(*inputs)
    finally:
        head.aggregation_order = actual_order


class FirstBatchOrderResponse:
    def __init__(self, native_order):
        self.native_order, self.stats = native_order, None

    @torch.no_grad()
    def __call__(self, head, inputs, output):
        if self.stats is not None: return
        native = reference_delta(head, inputs, self.native_order).float()
        alternate = output.detach().float()
        native_norm, alternate_norm = native.norm(dim=-1), alternate.norm(dim=-1)
        difference_norm = (alternate-native).norm(dim=-1)
        native_valid = native_norm > 1e-12
        both_valid = native_valid & (alternate_norm > 1e-12)
        cosine = ((native*alternate).sum(-1)/(native_norm*alternate_norm).clamp_min(1e-24)).clamp(-1, 1)
        self.stats = dict(images=output.shape[0], queries=native_norm.numel(),
            difference_squared_sum=float(difference_norm.double().square().sum()),
            native_squared_sum=float(native_norm.double().square().sum()),
            alternate_squared_sum=float(alternate_norm.double().square().sum()),
            native_norm_sum=float(native_norm.double().sum()), alternate_norm_sum=float(alternate_norm.double().sum()),
            relative_l2_sum=float((difference_norm[native_valid]/native_norm[native_valid]).double().sum()),
            cosine_sum=float(cosine[both_valid].double().sum()),
            native_nonzero_queries=int(native_valid.sum()), both_nonzero_queries=int(both_valid.sum()),
            alternate_nonzero_queries=int((alternate_norm > 1e-12).sum()))
        # Returning None leaves the actual alternate-order detector output intact.


def summarize_response(shards):
    total = {key: sum(row[key] for row in shards) for key in shards[0]}
    return dict(scope='First validation batch on each of8 ranks only; no full-dataset representation claim',
        images=total['images'], queries=total['queries'],
        relative_l2_rms=math.sqrt(total['difference_squared_sum']/total['native_squared_sum'])
            if total['native_squared_sum'] else None,
        mean_query_relative_l2=total['relative_l2_sum']/total['native_nonzero_queries']
            if total['native_nonzero_queries'] else None,
        mean_cosine_nonzero=total['cosine_sum']/total['both_nonzero_queries']
            if total['both_nonzero_queries'] else None,
        native_delta_mean_norm=total['native_norm_sum']/total['queries'],
        alternate_delta_mean_norm=total['alternate_norm_sum']/total['queries'],
        native_zero_queries=total['queries']-total['native_nonzero_queries'],
        alternate_zero_queries=total['queries']-total['alternate_nonzero_queries'],
        zero_norm_threshold=1e-12, same_q_points_attention_and_evidence=True,
        extra_image_sampling=False, actual_detector_output_unchanged_by_hook=True)


@torch.no_grad()
def run(args):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate
    from tools.preflight_query_boundary_point_content import restore_retained_weights
    from tools.query_boundary_point_content import install_boundary_point_content
    from tools.train_boundary_query import write_json
    from tools.train_query_full80 import validate_protocol

    if args.epoch <= 0: raise ValueError('Epoch must be positive')
    dist_utils.setup_distributed(seed=0)
    output, failed = Path(args.output_dir), False
    try:
        if dist_utils.get_world_size() != 8: raise ValueError('Expected one full eight-GPU evaluation node')
        if dist_utils.is_main_process(): output.mkdir(parents=True, exist_ok=False)
        torch.distributed.barrier()
        cfg = YAMLConfig(args.config)
        validate_protocol(cfg, 'sampling')
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        model = cfg.model
        bridge = install_boundary_point_content(model)
        base = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        if base.get('epoch') != 87 or len(base['ema']['module']) != 1284:
            raise ValueError('Expected the retained single-layer epoch88 EMA baseline')
        restore_retained_weights(model, base['ema']['module'])
        baseline_metrics = base['metrics']['coco_eval_bbox']
        del base
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', dist_utils.get_rank())))
        model.float().to(device).eval().requires_grad_(False)
        criterion, postprocessor = cfg.criterion.to(device).eval(), cfg.postprocessor.to(device).eval()
        loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(loader.dataset) != 548: raise ValueError('Expected all548 validation images')
        comparisons = {}
        for native_order, alternate_order in (('point', 'pooled'), ('pooled', 'point')):
            path = Path(args.pair_dir)/native_order/f'epoch_{args.epoch:02d}.pth'
            state = torch.load(path, map_location='cpu', weights_only=False)
            if (state.get('aggregation_order') != native_order or state.get('arm') != native_order
                    or state.get('completed_epochs') != args.epoch or state.get('epoch') != args.epoch-1
                    or state.get('data_epoch') != 88+args.epoch-1
                    or state.get('initialization_component') != 'ema' or state.get('seed') != 0
                    or Path(state.get('source_checkpoint', '')).resolve() != Path(args.checkpoint).resolve()
                    or not isinstance(state.get('head_state'), dict)
                    or not isinstance(state.get('metrics'), list) or len(state['metrics']) != 12):
                raise ValueError(f'Head checkpoint source/arm/epoch/mode mismatch: {path}')
            bridge.point_head.load_state_dict(state['head_state'], strict=True)
            native_metrics = state['metrics']
            del state
            bridge.point_head.aggregation_order = alternate_order
            observer = FirstBatchOrderResponse(native_order)
            handle = bridge.point_head.register_forward_hook(observer)
            try:
                result, _ = evaluate(model, criterion, postprocessor, loader, cfg.evaluator,
                    device, epoch=88+args.epoch-1, use_wandb=False)
            finally:
                handle.remove()
            if bridge.point_head.aggregation_order != alternate_order or observer.stats is None:
                raise RuntimeError('Response hook did not preserve the evaluated computation order')
            alternate_metrics = result['coco_eval_bbox']
            if len(alternate_metrics) != 12: raise RuntimeError('Expected all12 alternate-order metrics')
            response = summarize_response(dist_utils.all_gather(observer.stats))
            report = dict(passed=True, head_checkpoint=str(path.resolve()), source_checkpoint=args.checkpoint,
                head_training_order=native_order, evaluated_order=alternate_order,
                head_weights_strictly_loaded=True, completed_training_epochs=args.epoch,
                native_metrics_from_checkpoint=native_metrics, alternate_metrics=alternate_metrics,
                alternate_minus_native_metric_points=[100*(a-b) for a, b in zip(alternate_metrics, native_metrics)],
                alternate_minus_baseline_metric_points=[100*(a-b) for a, b in zip(alternate_metrics, baseline_metrics)],
                head_response_first_batch=response, trained=False, precision='FP32_no_autocast')
            comparisons[native_order] = report
            if dist_utils.is_main_process(): write_json(output/f'{native_order}_weights_{alternate_order}_order.json', report)
        if dist_utils.is_main_process():
            write_json(output/'summary.json', dict(passed=True, trained=False, source_checkpoint=args.checkpoint,
                pair_dir=args.pair_dir, completed_training_epochs=args.epoch, images_per_evaluation=548,
                full_evaluations=2, native_arms_reevaluated=False, baseline_metrics=baseline_metrics,
                comparisons=comparisons,
                interpretation='Fixed weights, changed computation order; head response measured on first batches only'))
        torch.distributed.barrier()
    except BaseException as error:
        failed = True
        output.mkdir(parents=True, exist_ok=True)
        write_json(output/f'failure_rank{dist_utils.get_rank()}.json', dict(error=repr(error)))
        raise
    finally:
        if failed and torch.distributed.is_initialized(): torch.distributed.destroy_process_group()
        else: dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--pair-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--epoch', type=int, default=2)
    run(parser.parse_args())
