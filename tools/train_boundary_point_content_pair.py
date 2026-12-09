#!/usr/bin/env python3
"""Short matched-parameter point/pooled experiment with the retained detector frozen."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.preflight_query_boundary_point_content import restore_retained_weights, set_probe_training_mode

ARMS = ('point', 'pooled')


def make_paired_models(model):
    models = dict(point=model, pooled=copy.deepcopy(model))
    for arm, current in models.items():
        current.boundary_content.point_head.aggregation_order = arm
        if bool(current.boundary_content.point_head.content_out.count_nonzero()):
            raise ValueError('Both new output projections must start at zero')
        set_probe_training_mode(current)
    first, second = (models[arm].state_dict() for arm in ARMS)
    if first.keys() != second.keys() or any(not torch.equal(value, second[key]) for key, value in first.items()):
        raise ValueError('Point and pooled models must have identical initial state')
    return models


def capture_torch_rng():
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_torch_rng(state):
    torch.set_rng_state(state['cpu'])
    if state['cuda'] is not None: torch.cuda.set_rng_state(state['cuda'])


def same_torch_rng(first, second):
    return torch.equal(first['cpu'], second['cpu']) and (
        first['cuda'] is None and second['cuda'] is None
        or first['cuda'] is not None and second['cuda'] is not None
        and torch.equal(first['cuda'], second['cuda']))


def check_frozen_base(model, weights):
    actual = model.state_dict()
    if any(not torch.equal(actual[key].detach().cpu(), value) for key, value in weights.items()):
        raise RuntimeError('Retained detector parameters or buffers changed')


def run(args):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate
    from tools.query_boundary_point_content import install_boundary_point_content
    from tools.train_boundary_query import guard_raw_losses, write_json
    from tools.train_query_full80 import criterion_fp32_inputs, validate_protocol

    if args.epochs <= 0: raise ValueError('Epoch count must be positive')
    dist_utils.setup_distributed(seed=0)
    output, failed = Path(args.output_dir), False
    try:
        if dist_utils.get_world_size() != 8: raise ValueError('Expected one full eight-GPU node')
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            for arm in ARMS: (output/arm).mkdir()
        torch.distributed.barrier()
        cfg = YAMLConfig(args.config)
        validate_protocol(cfg, 'sampling')
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            raw = cfg.model
            install_boundary_point_content(raw)
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        weights, baseline = checkpoint['ema']['module'], checkpoint['metrics']['coco_eval_bbox']
        if checkpoint.get('epoch') != 87 or len(weights) != 1284 or len(baseline) != 12:
            raise ValueError('Expected the fixed single-layer epoch88 best EMA')
        added = restore_retained_weights(raw, weights)
        del checkpoint
        models = make_paired_models(raw)
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', dist_utils.get_rank())))
        for model in models.values(): model.float().to(device)
        criteria = dict(point=cfg.criterion, pooled=copy.deepcopy(cfg.criterion))
        for criterion in criteria.values():
            criterion.to(device)
            criterion.register_forward_pre_hook(criterion_fp32_inputs, with_kwargs=True)
            guard_raw_losses(getattr(criterion, 'base_criterion', criterion))
        postprocessor = cfg.postprocessor.to(device).eval()
        val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(val_loader.dataset) != 548: raise ValueError('Expected all548 validation images')
        with torch.no_grad():
            initial, _ = evaluate(models['pooled'], criteria['pooled'], postprocessor,
                val_loader, cfg.evaluator, device, epoch=87, use_wandb=False)
        initial_deviation = max(abs(a-b) for a, b in zip(initial['coco_eval_bbox'], baseline))
        if initial_deviation > 1e-8: raise RuntimeError('Zero-output pooled arm failed source reproduction')
        optimizers, scalers, parallel = {}, {}, {}
        successful = {arm: 0 for arm in ARMS}
        for arm, model in models.items():
            set_probe_training_mode(model)
            if sum(parameter.numel() for parameter in model.boundary_content.point_head.parameters()) != 45312:
                raise ValueError('Expected equal45312-parameter heads')
            parallel[arm] = dist_utils.warp_model(model, sync_bn=False, find_unused_parameters=True)
            optimizers[arm] = torch.optim.AdamW(model.boundary_content.point_head.parameters(),
                lr=1e-4, betas=tuple(cfg.yaml_cfg['optimizer']['betas']),
                weight_decay=cfg.yaml_cfg['optimizer']['weight_decay'])
            scalers[arm] = copy.deepcopy(cfg.scaler)
            if optimizers[arm].state or scalers[arm].get_scale() != 256.:
                raise ValueError('Expected fresh optimizers and independent AMP scalers')
            def count_update(_optimizer, _args, _kwargs, name=arm): successful[name] += 1
            optimizers[arm].register_step_post_hook(count_update)
        loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
        if len(loader.dataset) != 6471 or len(loader) != 404:
            raise ValueError('Expected6471 training images and404 batches per epoch')
        loader.generator = torch.Generator().manual_seed(dist_utils.get_rank())
        dist_utils.setup_seed(0)
        protocol = dict(checkpoint=args.checkpoint, initialization_component='ema', source_epoch=87,
            epochs=args.epochs, data_epochs=[88, 88+args.epochs-1], resolution=640,
            world_size=8, total_batch_size=16, train_images=6471, val_images=548,
            seed=0, arms=list(ARMS), new_head_parameters_each=45312, added_state_keys=added,
            initial_states_identical=True, baseline_ema_metrics=baseline,
            original_parameters_and_batchnorm_frozen=True, only_new_head_trained=True,
            optimizer=dict(type='AdamW', lr=1e-4, betas=cfg.yaml_cfg['optimizer']['betas'],
                weight_decay=cfg.yaml_cfg['optimizer']['weight_decay'], clip_max_norm=cfg.clip_max_norm),
            loss='Full original weighted criterion including auxiliary and DN losses',
            new_head_ema=False, scheduler=None, same_batch_single_loader=True,
            rng='Restore CPU/current-CUDA state before pooled arm; verify equal ending states',
            control='Same parameterization and input candidates, only nonlinear/aggregation order differs',
            scope='Short frozen-detector comparison; does not establish or rule out full-model adaptation')
        if dist_utils.is_main_process():
            write_json(output/'provenance.json', protocol)
            write_json(output/'initial_validation.json', dict(passed=True, arm='pooled',
                metrics=initial['coco_eval_bbox'], max_reproduction_deviation=initial_deviation,
                interpretation='Zero-output baseline, not an improvement result'))
        history, skipped = [], {arm: 0 for arm in ARMS}
        started = time.monotonic()
        for epoch in range(args.epochs):
            data_epoch = 88+epoch
            loader.set_epoch(data_epoch)
            loader.sampler.set_epoch(data_epoch)
            for arm in ARMS:
                set_probe_training_mode(models[arm])
                criteria[arm].train()
            totals = {arm: [0., 0.] for arm in ARMS}
            before_epoch = dict(successful)
            skipped_before = dict(skipped)
            for batch, (images, targets) in enumerate(loader):
                images = images.to(device)
                if images.shape[0] != 2 or tuple(images.shape[-2:]) != (640, 640):
                    raise ValueError('Expected two weak-augmentation640 images per GPU')
                targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                            for key, value in target.items()} for target in targets]
                rng_before = capture_torch_rng()
                statuses = []
                first_predictions = None
                for arm in ARMS:
                    if arm == 'pooled': restore_torch_rng(rng_before)
                    optimizer, scaler = optimizers[arm], scalers[arm]
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type='cuda'):
                        predictions = parallel[arm](images, targets=targets)
                    if epoch == 0 and batch == 0:
                        if arm == 'point':
                            first_predictions = {key: predictions[key].detach().clone() for key in ('pred_boxes', 'pred_logits')}
                        elif any(not torch.equal(predictions[key], value) for key, value in first_predictions.items()):
                            raise RuntimeError('Initial point/pooled predictions differ on the identical training batch')
                    stats = models[arm].boundary_content.last_stats
                    if (not stats.get('dn_exact', False) or stats.get('dn_queries', 0) <= 0
                            or stats.get('native_grid_sample_calls') != 3):
                        raise RuntimeError('Expected unchanged DN prefix and three native sampling calls')
                    with torch.autocast(device_type='cuda', enabled=False):
                        losses = criteria[arm](predictions, targets, epoch=data_epoch, step=batch,
                            global_step=data_epoch*len(loader)+batch, epoch_step=len(loader))
                    if not any('aux' in key for key in losses) or not any('dn' in key for key in losses):
                        raise RuntimeError('Original auxiliary and DN supervision must both remain present')
                    loss = sum(losses.values())
                    if not bool(torch.isfinite(loss)): raise RuntimeError('Nonfinite full-criterion loss')
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(models[arm].boundary_content.point_head.parameters(), cfg.clip_max_norm)
                    previous = successful[arm]
                    scaler.step(optimizer)
                    scaler.update()
                    stepped = successful[arm] == previous+1
                    statuses.append(int(stepped))
                    skipped[arm] += int(not stepped)
                    totals[arm][0] += float(loss.detach())
                    totals[arm][1] += float(stats['point_relative_change'])
                    if arm == 'point': rng_after_point = capture_torch_rng()
                    elif not same_torch_rng(rng_after_point, capture_torch_rng()):
                        raise RuntimeError('Point and pooled consumed different random trajectories')
                    del predictions, losses, loss
                del first_predictions
                successful_ranks = torch.tensor(statuses, device=device, dtype=torch.int64)
                torch.distributed.all_reduce(successful_ranks)
                counts = successful_ranks.tolist()
                if counts[0] != counts[1] or any(count not in (0, 8) for count in counts):
                    if dist_utils.is_main_process():
                        write_json(output/'fairness_failure.json', dict(epoch=epoch, batch=batch,
                            successful_ranks=dict(zip(ARMS, counts)), total_updates=successful,
                            total_skips=skipped, reason='AMP update/skip trajectories diverged'))
                    raise RuntimeError('AMP skip difference stopped the fair paired comparison')
                if dist_utils.is_main_process() and ((batch+1) % 100 == 0 or batch+1 == len(loader)):
                    print(json.dumps(dict(phase='paired_training', epoch=epoch+1, epochs=args.epochs,
                        batch=batch+1, batches=len(loader), updates=successful,
                        rank0_mean_loss={arm: totals[arm][0]/(batch+1) for arm in ARMS})), flush=True)
            epoch_rows = {}
            for arm in ARMS:
                sums = torch.tensor(totals[arm], device=device, dtype=torch.float64)
                torch.distributed.all_reduce(sums)
                means = (sums/(len(loader)*dist_utils.get_world_size())).tolist()
                with torch.no_grad():
                    metrics, _ = evaluate(models[arm], criteria[arm], postprocessor,
                        val_loader, cfg.evaluator, device, epoch=data_epoch, use_wandb=False)
                values = metrics['coco_eval_bbox']
                if len(values) != 12: raise RuntimeError('Expected twelve validation metrics')
                row = dict(arm=arm, epoch=epoch, completed_epochs=epoch+1, data_epoch=data_epoch,
                    metrics=values, loss_mean=means[0], point_relative_change_mean=means[1],
                    optimizer_updates=successful[arm]-before_epoch[arm],
                    skipped_updates=skipped[arm]-skipped_before[arm],
                    total_optimizer_updates=successful[arm], total_skipped_updates=skipped[arm],
                    dn_prefix_exact=True, native_grid_sample_calls=3,
                    minus_baseline_metric_points=[100*(a-b) for a, b in zip(values, baseline)],
                    elapsed_seconds=time.monotonic()-started)
                if row['optimizer_updates']+row['skipped_updates'] != 404:
                    raise RuntimeError('Unexpected paired epoch update budget')
                epoch_rows[arm] = row
                history.append(row)
                if dist_utils.is_main_process():
                    torch.save(dict(aggregation_order=arm, head_state=models[arm].boundary_content.point_head.state_dict(),
                        optimizer=optimizers[arm].state_dict(), scaler=scalers[arm].state_dict(),
                        source_checkpoint=args.checkpoint, initialization_component='ema', seed=0, **row),
                        output/arm/f'epoch_{epoch+1:02d}.pth')
                    with (output/'metrics.jsonl').open('a') as stream:
                        stream.write(json.dumps(row, allow_nan=False)+'\n')
            if dist_utils.is_main_process():
                write_json(output/'status.json', dict(status='evaluated', completed_epochs=epoch+1,
                    epochs=args.epochs, final=epoch_rows, fairness_preserved=True))
        for model in models.values(): check_frozen_base(model, weights)
        models['pooled'].boundary_content.point_enabled = False
        with torch.no_grad():
            off, _ = evaluate(models['pooled'], criteria['pooled'], postprocessor,
                val_loader, cfg.evaluator, device, epoch=87, use_wandb=False)
        off_deviation = max(abs(a-b) for a, b in zip(off['coco_eval_bbox'], baseline))
        if off_deviation > 1e-8: raise RuntimeError('Disabling the new branch did not restore baseline metrics')
        if dist_utils.is_main_process():
            write_json(output/'summary.json', dict(passed=True, epochs=args.epochs,
                completed_epochs=args.epochs, fairness_preserved=True, baseline_metrics=baseline,
                initial_states_identical=True, first_training_batch_predictions_exact=True,
                cpu_cuda_rng_trajectories_identical=True, retained_base_state_exact_for_both=True,
                initial_validation_max_deviation=initial_deviation,
                final_pooled_off_metrics=off['coco_eval_bbox'], final_pooled_off_max_deviation=off_deviation,
                final=epoch_rows, epoch_records=history,
                point_minus_pooled_metric_points=[100*(a-b) for a, b in zip(
                    epoch_rows['point']['metrics'], epoch_rows['pooled']['metrics'])],
                scope='Short frozen-detector comparison; no conclusion about full-model adaptation',
                head_checkpoints='Per-epoch head_state, optimizer and scaler only; aggregation_order must be restored explicitly'))
            write_json(output/'status.json', dict(status='completed', completed_epochs=args.epochs,
                epochs=args.epochs, final=epoch_rows, fairness_preserved=True, baseline_off_exact=True))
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
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--epochs', type=int, default=2)
    run(parser.parse_args())
