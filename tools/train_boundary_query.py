#!/usr/bin/env python3
"""Paired 24-epoch continuation of the archived six-layer G5."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_g5_checkpoint(model, path):
    checkpoint = torch.load(path, map_location='cpu')
    state = checkpoint['ema']['module']
    expected = model.state_dict()
    new_keys = {key for key in expected if key.startswith('frontend.')}
    if set(state) != set(expected) - new_keys:
        raise ValueError(f'Original G5 keys differ: missing={sorted(set(expected)-new_keys-set(state))}, '
                         f'unexpected={sorted(set(state)-set(expected))}')
    for key, value in state.items():
        if value.shape != expected[key].shape:
            raise ValueError(f'Original G5 shape differs: {key}')
    result = model.load_state_dict(state, strict=not new_keys)
    if set(result.missing_keys) != new_keys or result.unexpected_keys:
        raise ValueError(f'Unexpected checkpoint load result: {result}')
    return dict(initialized_new_keys=sorted(new_keys), original_tensors=len(state),
                source_epoch=checkpoint.get('last_epoch', checkpoint.get('epoch')))


def optimizer_groups(model):
    norms = (nn.LayerNorm, nn.GroupNorm, nn.modules.batchnorm._BatchNorm,
             nn.modules.instancenorm._InstanceNorm)
    norm_ids = {id(p) for module in model.modules() if isinstance(module, norms)
                for p in module.parameters(recurse=False)}
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        prefix = name.split('.')[0]
        if prefix == 'backbone':
            lr = 1e-5
        elif prefix in ('encoder', 'decoder', 'refiner'):
            lr = 2.5e-5
        elif prefix == 'frontend':
            lr = 1e-3
        else:
            raise ValueError(f'Unexpected trainable parameter: {name}')
        decay = 0.0 if id(parameter) in norm_ids else 1.25e-4
        groups.setdefault((lr, decay), []).append(parameter)
    return [dict(params=params, lr=lr, weight_decay=decay)
            for (lr, decay), params in groups.items()]


def criterion_inputs(value):
    """Disabling autocast alone does not cast already-half decoder outputs."""
    if isinstance(value, torch.Tensor):
        return value.float() if value.is_floating_point() else value
    if isinstance(value, dict):
        return {key: criterion_inputs(item) for key, item in value.items()}
    if isinstance(value, list):
        return [criterion_inputs(item) for item in value]
    if isinstance(value, tuple):
        return tuple(criterion_inputs(item) for item in value)
    return value


def require_finite(value, path='output'):
    if isinstance(value, torch.Tensor) and value.is_floating_point():
        if not torch.isfinite(value).all():
            raise FloatingPointError(f'Nonfinite {path}')
    elif isinstance(value, dict):
        for key, item in value.items():
            require_finite(item, f'{path}.{key}')
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            require_finite(item, f'{path}[{index}]')


def guard_raw_losses(criterion):
    """Check native losses before DFINECriterion's final nan_to_num."""
    original = criterion.get_loss
    def checked(*args, **kwargs):
        losses = original(*args, **kwargs)
        require_finite({key: value for key, value in losses.items()
                        if criterion.weight_dict.get(key, 0) != 0}, 'raw_loss')
        return losses
    criterion.get_loss = checked


def scaled_step(scaler, optimizer, ema, model):
    before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    stepped = scaler.get_scale() >= before
    if stepped:
        ema.update(model)
    return stepped


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.optim.ema import ModelEMA
    from src.solver.det_engine import evaluate
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    dist_utils.setup_distributed(seed=args.seed)
    if dist_utils.get_world_size() != 8:
        raise ValueError('The paired training protocol requires exactly 8 GPU processes')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', rank)))
    output = Path(args.output_dir)
    if dist_utils.is_main_process():
        output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    cfg = YAMLConfig(args.config)
    if cfg.yaml_cfg['epochs'] != 24 or cfg.yaml_cfg['train_dataloader']['total_batch_size'] != 32:
        raise ValueError('Expected 24 epochs and total batch size 32')
    if cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0:
        raise ValueError('DDF must be off')
    # Different module counts do not change paired loader/DN random streams.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        raw_model = cfg.model
    provenance = load_g5_checkpoint(raw_model, args.checkpoint)
    raw_model.to(device)
    if cfg.yaml_cfg.get('sync_bn', False):
        raw_model = nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)
    criterion = cfg.criterion.to(device)
    guard_raw_losses(getattr(criterion, 'base_criterion', criterion))
    postprocessor = cfg.postprocessor.to(device)
    train_loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
    val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    for loader, offset in ((train_loader, 0), (val_loader, 100000)):
        loader.generator = torch.Generator().manual_seed(args.seed + offset + rank)
        if isinstance(loader.sampler, torch.utils.data.RandomSampler):
            loader.sampler.generator = loader.generator
        if isinstance(loader.sampler, torch.utils.data.DistributedSampler):
            loader.sampler.seed = args.seed + offset
    if len(train_loader.dataset) != 6471 or len(val_loader.dataset) != 548:
        raise ValueError('Expected the fixed 6471 train / 548 val split')
    optimizer = torch.optim.AdamW(optimizer_groups(raw_model), betas=(0.9, 0.999))
    scaler = torch.cuda.amp.GradScaler(init_scale=1024)
    ema = ModelEMA(raw_model, decay=0.999, warmups=0)
    model = dist_utils.warp_model(raw_model, find_unused_parameters=True)
    if dist_utils.is_main_process():
        (output / 'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
        write_json(output / 'provenance.json', dict(checkpoint=str(Path(args.checkpoint).resolve()),
                   checkpoint_load=provenance, seed=args.seed, world_size=8,
                   source=str(ROOT), model_init_seed=0, ema_decay=0.999, ema_warmups=0,
                   backbone_lr=1e-5, g5_lr=2.5e-5, frontend_lr=1e-3, weight_decay=1.25e-4,
                   amp_init_scale=1024, fixed_lr=True, criterion_fp32=True))
    evaluator = cfg.evaluator
    def validate(epoch):
        stats, _ = evaluate(ema.module, criterion, postprocessor, val_loader, evaluator,
                            device, epoch=epoch, use_wandb=False)
        return stats
    initial = validate(-1)
    if dist_utils.is_main_process():
        write_json(output / 'initial_metrics.json', initial)
        write_json(output / 'status.json', dict(status='training', completed_epochs=0,
                   initial_ap=initial['coco_eval_bbox'][0]))
    best_ap, total_skipped = float('-inf'), 0
    for epoch in range(24):
        start = time.monotonic()
        train_loader.set_epoch(epoch)
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        model.train()
        criterion.train()
        actual = skipped = 0
        loss_sums = {}
        for step, (samples, targets) in enumerate(train_loader):
            samples = samples.to(device)
            targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                        for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                outputs = model(samples, targets=targets)
            with torch.cuda.amp.autocast(enabled=False):
                losses = criterion(criterion_inputs(outputs), targets, epoch=epoch,
                                   step=step, global_step=epoch * len(train_loader) + step)
                loss = sum(losses.values())
                require_finite(loss, 'total_loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.yaml_cfg['clip_max_norm'])
            stepped = scaled_step(scaler, optimizer, ema, model)
            actual += int(stepped)
            skipped += int(not stepped)
            for key, value in losses.items():
                loss_sums[key] = loss_sums.get(key, 0.0) + value.detach()
            if step % 50 == 0 and dist_utils.is_main_process():
                print(json.dumps(dict(epoch=epoch, step=step, steps=len(train_loader),
                      loss=float(loss.detach()), grad_norm=float(grad_norm), amp_scale=scaler.get_scale(),
                      optimizer_updated=stepped)), flush=True)
        total_skipped += skipped
        # Every rank must agree on scaler skips before EMA evaluation.
        updates = dist_utils.all_gather((actual, skipped))
        if len(set(updates)) != 1 or actual == 0:
            raise RuntimeError(f'Invalid optimizer update counts across ranks: {updates}')
        stats = validate(epoch)
        ap = stats['coco_eval_bbox'][0]
        improved = ap > best_ap
        best_ap = max(best_ap, ap)
        averages = dist_utils.reduce_dict({key: value / len(train_loader) for key, value in loss_sums.items()})
        record = dict(epoch=epoch, completed_epochs=epoch+1, metrics=stats,
                      initial_ap=initial['coco_eval_bbox'][0], best_ap=best_ap,
                      actual_updates=actual, skipped_updates=skipped,
                      total_skipped_updates=total_skipped, ema_updates=ema.updates,
                      elapsed_seconds=time.monotonic()-start,
                      **{f'loss/{key}': float(value) for key, value in averages.items()})
        if dist_utils.is_main_process():
            state = dict(model=raw_model.state_dict(), ema=ema.state_dict(),
                         optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                         epoch=epoch, last_epoch=epoch, completed_epochs=epoch+1,
                         optimizer_updates=ema.updates, args=vars(args),
                         initial_metrics=initial, metrics=stats)
            torch.save(state, output / 'last.pth')
            if improved:
                torch.save(state, output / 'best.pth')
            with (output / 'metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(record, allow_nan=False) + '\n')
            write_json(output / 'status.json', dict(status='completed' if epoch == 23 else 'training',
                       completed_epochs=epoch+1, best_ap=best_ap, optimizer_updates=ema.updates))
            print(json.dumps(record, allow_nan=False), flush=True)
    dist_utils.cleanup()


if __name__ == '__main__':
    main()
