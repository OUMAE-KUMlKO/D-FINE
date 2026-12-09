#!/usr/bin/env python3
"""Continue only a trained point/pooled head for a short additional training window."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.preflight_query_boundary_point_content import restore_retained_weights, set_probe_training_mode
from tools.train_boundary_point_content_pair import check_frozen_base


def optimizer_steps(optimizer):
    states = list(optimizer.state.values())
    steps = [int(value['step']) for value in states if 'step' in value]
    if not steps or len(steps) != len(states) or min(steps) != max(steps):
        raise ValueError('Head optimizer step history is incomplete or inconsistent')
    return steps[0]


def restore_head_training_state(head, optimizer, scaler, checkpoint):
    mode = checkpoint.get('aggregation_order')
    if mode not in ('point', 'pooled'): raise ValueError('Expected a point or pooled head checkpoint')
    head.aggregation_order = mode
    head.load_state_dict(checkpoint['head_state'], strict=True)
    optimizer.load_state_dict(checkpoint['optimizer'])
    scaler.load_state_dict(checkpoint['scaler'])
    if optimizer_steps(optimizer) != checkpoint['total_optimizer_updates']:
        raise ValueError('Head optimizer update count was not restored')
    if scaler.state_dict() != checkpoint['scaler']:
        raise ValueError('AMP scaler history was not restored')
    if any(group['lr'] != 1e-4 for group in optimizer.param_groups):
        raise ValueError('Head continuation keeps the original1e-4 learning rate')


def source_metadata(checkpoint, base_path):
    completed = checkpoint.get('completed_epochs', 0)
    updates, skips = checkpoint.get('total_optimizer_updates', -1), checkpoint.get('total_skipped_updates', -1)
    mode = checkpoint.get('aggregation_order')
    if (mode not in ('point', 'pooled') or checkpoint.get('arm') != mode
            or not isinstance(completed, int) or completed <= 0
            or checkpoint.get('epoch') != completed-1 or checkpoint.get('data_epoch') != 88+completed-1
            or checkpoint.get('seed') != 0 or checkpoint.get('initialization_component') != 'ema'
            or Path(checkpoint.get('source_checkpoint', '')).resolve() != Path(base_path).resolve()
            or updates <= 0 or skips < 0 or updates+skips != completed*404
            or not isinstance(checkpoint.get('metrics'), list) or len(checkpoint['metrics']) != 12
            or any(not isinstance(checkpoint.get(key), dict) or not checkpoint[key]
                   for key in ('head_state', 'optimizer', 'scaler'))):
        raise ValueError('Selected head source, mode, epoch or update history is inconsistent')
    return dict(aggregation_order=mode, completed_epochs=completed, optimizer_updates=updates,
                skipped_updates=skips, metrics=checkpoint['metrics'])


def run(args):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate
    from tools.query_boundary_point_content import install_boundary_point_content
    from tools.train_boundary_query import guard_raw_losses, write_json
    from tools.train_query_full80 import criterion_fp32_inputs, validate_protocol

    if args.epochs <= 0: raise ValueError('Additional epoch count must be positive')
    dist_utils.setup_distributed(seed=0)
    output, failed = Path(args.output_dir), False
    try:
        if dist_utils.get_world_size() != 8: raise ValueError('Expected one full eight-GPU node')
        if dist_utils.is_main_process(): output.mkdir(parents=True, exist_ok=False)
        torch.distributed.barrier()
        cfg = YAMLConfig(args.config)
        validate_protocol(cfg, 'sampling')
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            raw = cfg.model
            install_boundary_point_content(raw)
        base = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        weights, baseline = base['ema']['module'], base['metrics']['coco_eval_bbox']
        if base.get('epoch') != 87 or len(weights) != 1284:
            raise ValueError('Expected the retained single-layer epoch88 EMA baseline')
        restore_retained_weights(raw, weights)
        del base
        selected = torch.load(args.head_checkpoint, map_location='cpu', weights_only=False)
        info = source_metadata(selected, args.checkpoint)
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', dist_utils.get_rank())))
        raw.float().to(device)
        set_probe_training_mode(raw)
        head = raw.boundary_content.point_head
        if sum(parameter.numel() for parameter in head.parameters()) != 45312:
            raise ValueError('Expected the unchanged45312-parameter head')
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4,
            betas=tuple(cfg.yaml_cfg['optimizer']['betas']), weight_decay=cfg.yaml_cfg['optimizer']['weight_decay'])
        scaler = cfg.scaler
        restore_head_training_state(head, optimizer, scaler, selected)
        del selected
        criterion = cfg.criterion.to(device)
        criterion.register_forward_pre_hook(criterion_fp32_inputs, with_kwargs=True)
        guard_raw_losses(getattr(criterion, 'base_criterion', criterion))
        postprocessor = cfg.postprocessor.to(device).eval()
        val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(val_loader.dataset) != 548: raise ValueError('Expected all548 validation images')
        with torch.no_grad():
            initial, _ = evaluate(raw, criterion, postprocessor, val_loader, cfg.evaluator,
                device, epoch=88+info['completed_epochs']-1, use_wandb=False)
        deviation = max(abs(a-b) for a, b in zip(initial['coco_eval_bbox'], info['metrics']))
        if deviation > 1e-8: raise RuntimeError('Restored head failed to reproduce all12 source metrics')
        set_probe_training_mode(raw)
        parallel = dist_utils.warp_model(raw, sync_bn=False, find_unused_parameters=True)
        loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
        if len(loader.dataset) != 6471 or len(loader) != 404:
            raise ValueError('Expected6471 training images and404 batches per epoch')
        loader.generator = torch.Generator().manual_seed(dist_utils.get_rank())
        dist_utils.setup_seed(0)
        successful, skipped = [], 0
        optimizer.register_step_post_hook(lambda *_args: successful.append(1))
        protocol = dict(source_checkpoint=args.checkpoint, source_head_checkpoint=args.head_checkpoint,
            initialization_component='ema', aggregation_order=info['aggregation_order'], restored=info,
            additional_epochs=args.epochs, data_epochs=[88+info['completed_epochs'],
                88+info['completed_epochs']+args.epochs-1], new_head_parameters=45312,
            only_new_head_trained=True, original_parameters_and_batchnorm_frozen=True,
            optimizer_and_scaler_restored=True, learning_rate=1e-4, warmup=False, new_head_ema=False,
            rollback=False, total_batch_size=16, resolution=640, full_original_criterion=True,
            rng='Seed0 reset for this new window; optimizer/scaler continue, random trajectory is not an uninterrupted replay')
        if dist_utils.is_main_process():
            write_json(output/'provenance.json', protocol)
            write_json(output/'initial_validation.json', dict(passed=True,
                metrics=initial['coco_eval_bbox'], expected_metrics=info['metrics'],
                max_reproduction_deviation=deviation, restored=info, scaler_scale=scaler.get_scale()))
        history, started = [], time.monotonic()
        for window_epoch in range(args.epochs):
            epoch = info['completed_epochs']+window_epoch
            data_epoch = 88+epoch
            loader.set_epoch(data_epoch)
            loader.sampler.set_epoch(data_epoch)
            set_probe_training_mode(raw)
            criterion.train()
            before_updates, before_skips = len(successful), skipped
            totals = [0., 0.]
            for batch, (images, targets) in enumerate(loader):
                images = images.to(device)
                if images.shape[0] != 2 or tuple(images.shape[-2:]) != (640, 640):
                    raise ValueError('Expected two weak-augmentation640 images per GPU')
                targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                            for key, value in target.items()} for target in targets]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda'):
                    predictions = parallel(images, targets=targets)
                stats = raw.boundary_content.last_stats
                if (not stats.get('dn_exact', False) or stats.get('dn_queries', 0) <= 0
                        or stats.get('native_grid_sample_calls') != 3):
                    raise RuntimeError('Expected preserved DN prefix and three native sampling calls')
                with torch.autocast(device_type='cuda', enabled=False):
                    losses = criterion(predictions, targets, epoch=data_epoch, step=batch,
                        global_step=data_epoch*len(loader)+batch, epoch_step=len(loader))
                if not any('aux' in key for key in losses) or not any('dn' in key for key in losses):
                    raise RuntimeError('Original auxiliary and DN supervision must remain active')
                loss = sum(losses.values())
                if not bool(torch.isfinite(loss)): raise RuntimeError('Nonfinite full-criterion loss')
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(head.parameters(), cfg.clip_max_norm)
                previous = len(successful)
                scaler.step(optimizer)
                scaler.update()
                stepped = len(successful) == previous+1
                skipped += int(not stepped)
                successful_ranks = torch.tensor(int(stepped), device=device, dtype=torch.int64)
                torch.distributed.all_reduce(successful_ranks)
                if int(successful_ranks) not in (0, 8):
                    raise RuntimeError('AMP update/skip decisions diverged between ranks')
                totals[0] += float(loss.detach())
                totals[1] += float(stats['point_relative_change'])
                del predictions, losses, loss
                if dist_utils.is_main_process() and ((batch+1) % 100 == 0 or batch+1 == len(loader)):
                    print(json.dumps(dict(phase='head_continuation', window_epoch=window_epoch+1,
                        completed_prior_epochs=info['completed_epochs'], batch=batch+1, batches=len(loader),
                        updates=info['optimizer_updates']+len(successful), new_skips=skipped,
                        rank0_mean_loss=totals[0]/(batch+1))), flush=True)
            total_updates = info['optimizer_updates']+len(successful)
            if optimizer_steps(optimizer) != total_updates:
                raise RuntimeError('Restored AdamW update history lost continuity')
            sums = torch.tensor(totals, device=device, dtype=torch.float64)
            torch.distributed.all_reduce(sums)
            means = (sums/(len(loader)*dist_utils.get_world_size())).tolist()
            with torch.no_grad():
                metrics, _ = evaluate(raw, criterion, postprocessor, val_loader, cfg.evaluator,
                                      device, epoch=data_epoch, use_wandb=False)
            values = metrics['coco_eval_bbox']
            if len(values) != 12: raise RuntimeError('Expected twelve validation metrics')
            row = dict(arm=info['aggregation_order'], epoch=epoch, completed_epochs=epoch+1,
                window_epoch=window_epoch, continued_epochs=window_epoch+1, data_epoch=data_epoch,
                metrics=values, loss_mean=means[0], point_relative_change_mean=means[1],
                optimizer_updates=len(successful)-before_updates, skipped_updates=skipped-before_skips,
                total_optimizer_updates=total_updates, total_skipped_updates=info['skipped_updates']+skipped,
                scaler_scale=scaler.get_scale(), dn_prefix_exact=True, native_grid_sample_calls=3,
                minus_source_head_metric_points=[100*(a-b) for a, b in zip(values, info['metrics'])],
                minus_baseline_metric_points=[100*(a-b) for a, b in zip(values, baseline)],
                elapsed_seconds=time.monotonic()-started)
            if row['optimizer_updates']+row['skipped_updates'] != 404:
                raise RuntimeError('Unexpected continuation epoch update budget')
            history.append(row)
            if dist_utils.is_main_process():
                torch.save(dict(aggregation_order=info['aggregation_order'], head_state=head.state_dict(),
                    optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                    source_checkpoint=args.checkpoint, source_head_checkpoint=args.head_checkpoint,
                    initialization_component='ema', seed=0, rng_reset_for_new_window=True, **row),
                    output/f'epoch_{epoch+1:02d}.pth')
                with (output/'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                write_json(output/'status.json', dict(row, status='evaluated'))
        check_frozen_base(raw, weights)
        if dist_utils.is_main_process():
            write_json(output/'summary.json', dict(passed=True, aggregation_order=info['aggregation_order'],
                additional_epochs=args.epochs, completed_epochs=info['completed_epochs']+args.epochs,
                source_head_checkpoint=args.head_checkpoint, source_head_metrics=info['metrics'],
                baseline_metrics=baseline, initial_validation_max_deviation=deviation,
                retained_base_state_exact=True, final=history[-1], epoch_records=history,
                rng=protocol['rng'], scope='Short frozen-detector head continuation; no automatic rollback'))
            write_json(output/'status.json', dict(history[-1], status='completed', retained_base_state_exact=True))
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
    parser.add_argument('--head-checkpoint', required=True)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--output-dir', required=True)
    run(parser.parse_args())
