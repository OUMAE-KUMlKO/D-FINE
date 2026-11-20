#!/usr/bin/env python3
"""Query-content probes, C continuations, and fresh frontend training on frozen G5."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __package__:
    from .train_boundary_query import (criterion_inputs, guard_raw_losses, require_finite,
                                       scaled_step, write_json)
else:
    from train_boundary_query import (criterion_inputs, guard_raw_losses, require_finite,
                                      scaled_step, write_json)

CONTENT_PREFIX = 'frontend.content_head.'
FRONTEND_PREFIX = 'frontend.'
EXPECTED_AP = 29.701146 / 100
METRIC_TOLERANCE = 1e-5


def load_c_checkpoint(model, path):
    """Load every original C tensor; only the newly added content head may be absent."""
    checkpoint = torch.load(path, map_location='cpu')
    if not isinstance(checkpoint.get('ema'), dict) or 'module' not in checkpoint['ema']:
        raise ValueError('C initialization requires checkpoint[ema][module]')
    state, expected = checkpoint['ema']['module'], model.state_dict()
    new_keys = {key for key in expected if key.startswith(CONTENT_PREFIX)}
    old_frontend = {key for key in expected
                    if key.startswith('frontend.') and not key.startswith(CONTENT_PREFIX)}
    if not old_frontend or set(state) != set(expected) - new_keys:
        raise ValueError(f'C keys differ: missing={sorted(set(expected)-new_keys-set(state))}, '
                         f'unexpected={sorted(set(state)-(set(expected)-new_keys))}')
    for key, value in state.items():
        if value.shape != expected[key].shape:
            raise ValueError(f'C shape differs: {key}')
    loaded = model.load_state_dict(state, strict=not new_keys)
    if set(loaded.missing_keys) != new_keys or loaded.unexpected_keys:
        raise ValueError(f'Unexpected C checkpoint load result: {loaded}')
    return dict(initialized_new_keys=sorted(new_keys), original_tensors=len(state),
                source_epoch=checkpoint.get('last_epoch', checkpoint.get('epoch')))


def freeze_c_model(model):
    trainable = 0
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(CONTENT_PREFIX))
        trainable += int(parameter.requires_grad)
    if not trainable:
        raise ValueError('Frozen probe requires frontend.content_head parameters')


def load_g5_checkpoint(model, path):
    """Load the complete G5 EMA, leaving every freshly initialized frontend tensor intact."""
    checkpoint = torch.load(path, map_location='cpu')
    if (not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('ema'), dict)
            or not isinstance(checkpoint['ema'].get('module'), dict)):
        raise ValueError('G5 initialization requires checkpoint[ema][module]')
    state, expected = checkpoint['ema']['module'], model.state_dict()
    new_keys = {key for key in expected if key.startswith(FRONTEND_PREFIX)}
    g5_keys = set(expected) - new_keys
    if set(state) != g5_keys:
        raise ValueError(f'G5 keys differ: missing={sorted(g5_keys-set(state))}, '
                         f'unexpected={sorted(set(state)-g5_keys)}')
    for key, value in state.items():
        if not isinstance(value, torch.Tensor) or value.shape != expected[key].shape:
            raise ValueError(f'G5 shape differs: {key}')
    loaded = model.load_state_dict(state, strict=not new_keys)
    if set(loaded.missing_keys) != new_keys or loaded.unexpected_keys:
        raise ValueError(f'Unexpected G5 checkpoint load result: {loaded}')
    return dict(initialized_new_keys=sorted(new_keys), original_tensors=len(state),
                source_epoch=checkpoint.get('last_epoch', checkpoint.get('epoch')),
                checkpoint_component='ema.module', frontend_initialization='scratch',
                g5_source=str(Path(path).resolve()))


def freeze_g5_model(model):
    """Train all frontend parameters; the control does not need a content head."""
    trainable = 0
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(FRONTEND_PREFIX))
        trainable += int(parameter.requires_grad)
    if not trainable:
        raise ValueError('Frontend joint training requires frontend parameters')


def snapshot_frozen_g5(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            if not key.startswith(FRONTEND_PREFIX)}


def assert_frozen_g5_unchanged(model, ema, reference):
    """Check all original parameters and buffers in both the model and its EMA."""
    for label, module in (('model', model), ('ema', ema.module)):
        state = module.state_dict()
        for key, value in reference.items():
            if not torch.equal(state[key].detach().cpu(), value):
                raise RuntimeError(f'Frozen G5 {label} state changed: {key}')
    return True


class FrontendOnlyEMA:
    """EMA for the fresh frontend, retaining an exact copy of the frozen G5."""
    def __init__(self, model, decay=.999, warmups=0):
        if warmups != 0:
            raise ValueError('Frontend joint EMA requires warmups=0')
        self.module = deepcopy(self._unwrap(model)).eval()
        self.decay = decay
        self.warmups = warmups
        self.updates = 0
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _unwrap(model):
        return (model.module if isinstance(model, (nn.DataParallel,
                nn.parallel.DistributedDataParallel)) else model)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        state = self._unwrap(model).state_dict()
        for key, value in self.module.state_dict().items():
            if key.startswith(FRONTEND_PREFIX) and value.dtype.is_floating_point:
                value.mul_(self.decay).add_(state[key].detach(), alpha=1 - self.decay)

    def state_dict(self):
        return dict(module=self.module.state_dict(), updates=self.updates)


def set_training_mode(model, frozen):
    """Keep decoder training outputs and input gradients, while freezing BN buffers."""
    model.train()
    if frozen:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()


def query_optimizer_groups(model):
    norms = (nn.LayerNorm, nn.GroupNorm, nn.modules.batchnorm._BatchNorm,
             nn.modules.instancenorm._InstanceNorm)
    norm_ids = {id(p) for module in model.modules() if isinstance(module, norms)
                for p in module.parameters(recurse=False)}
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        prefix = name.split('.')[0]
        if name.startswith(CONTENT_PREFIX):
            family, lr = 'content_head', 1e-3
        elif prefix == 'backbone':
            family, lr = prefix, 1e-5
        elif prefix in ('encoder', 'decoder', 'refiner'):
            family, lr = 'g5', 2.5e-5
        elif prefix == 'frontend':
            family, lr = prefix, 1e-3
        else:
            raise ValueError(f'Unexpected trainable parameter: {name}')
        decay = 0.0 if id(parameter) in norm_ids else 1.25e-4
        groups.setdefault((family, lr, decay), []).append(parameter)
    return [dict(params=params, lr=lr, weight_decay=decay, name=family)
            for (family, lr, decay), params in groups.items()]


class _NoEMA:
    updates = 0

    def update(self, model):
        pass


def validate_total_batch_size(total_batch_size):
    if total_batch_size not in (8, 16, 32):
        raise ValueError('Expected total batch size 8, 16, or 32 for eight GPUs')


def validate_training_protocol(mode, supervision, epochs=None, total_batch_size=None):
    if supervision == 'normal_only' and mode != 'frozen':
        raise ValueError('normal_only content supervision requires mode=frozen')
    if total_batch_size is not None:
        validate_total_batch_size(total_batch_size)
    if mode == 'paired' and epochs is not None and epochs != 4:
        raise ValueError('Paired continuation requires exactly four epochs')
    if mode == 'frontend_joint':
        if epochs is not None and epochs != 5:
            raise ValueError('Frontend joint training requires exactly five epochs')
        if total_batch_size is not None and total_batch_size != 16:
            raise ValueError('Frontend joint training requires total batch size 16')


def initial_ap_matches_protocol(mode, ap):
    return mode == 'frontend_joint' or abs(ap - EXPECTED_AP) <= METRIC_TOLERANCE


def content_training_loss(losses, supervision):
    """Select the content-head objective without changing criterion losses or DN forward."""
    if supervision not in ('all', 'normal_only'):
        raise ValueError(f'Unsupported content supervision: {supervision}')
    return sum(value for key, value in losses.items()
               if supervision == 'all' or '_dn' not in key)


def capacity_train_steps(model, raw_model, criterion, train_loader, optimizer, scaler, ema, device):
    """Exercise both Adam-state creation and a subsequent update without retaining graphs."""
    set_training_mode(model, frozen=False)
    criterion.train()
    batches = iter(train_loader)
    for step in range(2):
        samples, targets = next(batches)
        samples = samples.to(device)
        targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                    for key, value in target.items()} for target in targets]
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=device.type == 'cuda'):
            outputs = model(samples, targets=targets)
        with torch.cuda.amp.autocast(enabled=False):
            losses = criterion(criterion_inputs(outputs), targets, epoch=0,
                               step=step, global_step=step)
            loss = sum(losses.values())
            require_finite(losses, 'capacity_losses')
            require_finite(loss, 'capacity_total_loss')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), .1)
        require_finite(grad_norm, 'capacity_grad_norm')
        stepped = scaled_step(scaler, optimizer, ema, model)
        del outputs, losses, loss, samples, targets
        if not stepped:
            raise RuntimeError(f'Capacity AMP skipped optimizer update {step + 1}')
    return dict(capacity_steps=2, optimizer_updates=2, skipped_updates=0, ema_updates=ema.updates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--mode', choices=('frozen', 'paired', 'capacity', 'frontend_joint'),
                        required=True)
    parser.add_argument('--max-updates', type=int, default=300)
    parser.add_argument('--content-supervision', choices=('all', 'normal_only'), default='all')
    args = parser.parse_args()
    validate_training_protocol(args.mode, args.content_supervision)
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.optim.ema import ModelEMA
    from src.solver.det_engine import evaluate
    import yaml

    if args.max_updates <= 0 or args.max_updates > 300:
        raise ValueError('Frozen probe budget must be between 1 and 300 updates')
    dist_utils.setup_distributed(seed=args.seed)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Query-content protocol requires exactly 8 GPU processes')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', rank)))
    frozen = args.mode == 'frozen'
    capacity = args.mode == 'capacity'
    frontend_joint = args.mode == 'frontend_joint'
    output = Path(args.output_dir)
    main_process = dist_utils.is_main_process()
    if main_process:
        output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    cfg = YAMLConfig(args.config)
    epochs = cfg.yaml_cfg['epochs']
    total_batch_size = cfg.yaml_cfg['train_dataloader']['total_batch_size']
    validate_training_protocol(args.mode, args.content_supervision, epochs, total_batch_size)
    if cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0:
        raise ValueError('DDF must remain off')
    if cfg.yaml_cfg['clip_max_norm'] != 0.1:
        raise ValueError('Expected gradient clipping at 0.1')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        raw_model = cfg.model
    provenance = (load_g5_checkpoint(raw_model, args.checkpoint) if frontend_joint
                  else load_c_checkpoint(raw_model, args.checkpoint))
    raw_model.to(device)
    if cfg.yaml_cfg.get('sync_bn', False):
        raw_model = nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)
    if frozen:
        freeze_c_model(raw_model)
    elif frontend_joint:
        freeze_g5_model(raw_model)
    frozen_state = ({key: value.detach().cpu().clone()
                     for key, value in raw_model.state_dict().items()
                     if not key.startswith(CONTENT_PREFIX)} if frozen and main_process else {})
    frozen_g5_state = snapshot_frozen_g5(raw_model) if frontend_joint and main_process else {}
    criterion = cfg.criterion.to(device)
    guard_raw_losses(getattr(criterion, 'base_criterion', criterion))
    postprocessor = cfg.postprocessor.to(device)
    train_loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
    val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    training_scale = None
    if capacity:
        scales = train_loader.collate_fn.scales
        if not scales or max(scales) != 800:
            raise ValueError('Capacity check requires a configured maximum training scale of 800')
        training_scale = max(scales)
        train_loader.collate_fn.scales = [training_scale]
    for loader, offset in ((train_loader, 0), (val_loader, 100000)):
        loader.generator = torch.Generator().manual_seed(args.seed + offset + rank)
        if isinstance(loader.sampler, torch.utils.data.RandomSampler):
            loader.sampler.generator = loader.generator
        if isinstance(loader.sampler, torch.utils.data.DistributedSampler):
            loader.sampler.seed = args.seed + offset
    if len(train_loader.dataset) != 6471 or len(val_loader.dataset) != 548:
        raise ValueError('Expected fixed 6471 train / 548 val split')
    optimizer = torch.optim.AdamW(query_optimizer_groups(raw_model), betas=(0.9, 0.999))
    scaler = torch.cuda.amp.GradScaler(init_scale=1024)
    ema = (_NoEMA() if frozen else FrontendOnlyEMA(raw_model, decay=.999, warmups=0)
           if frontend_joint else ModelEMA(raw_model, decay=0.999, warmups=0))
    model = dist_utils.warp_model(raw_model, find_unused_parameters=True)
    if main_process:
        if not capacity:
            (output / 'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
        write_json(output / 'provenance.json', dict(checkpoint=str(Path(args.checkpoint).resolve()),
                   checkpoint_load=provenance, seed=args.seed, mode=args.mode, world_size=8,
                   content_supervision=args.content_supervision,
                   total_batch_size=total_batch_size, per_gpu_batch_size=total_batch_size // 8,
                   training_scale=training_scale, capacity_steps=2 if capacity else None,
                   source=str(ROOT), model_init_seed=0, epochs=None if frozen else epochs,
                   max_updates=args.max_updates if frozen else None, ema_decay=None if frozen else .999,
                   ema_warmups=0, backbone_lr=0 if frontend_joint else 1e-5,
                   g5_lr=0 if frontend_joint else 2.5e-5, frontend_lr=1e-3,
                   content_head_lr=1e-3, weight_decay=1.25e-4, norm_weight_decay=0,
                   amp_init_scale=1024, fixed_lr=True, criterion_fp32=True,
                   expected_initial_ap=None if frontend_joint else EXPECTED_AP,
                   initial_ap_tolerance=None if frontend_joint else METRIC_TOLERANCE,
                   frozen_g5=frontend_joint,
                   frontend_initialization='scratch' if frontend_joint else 'C_checkpoint',
                   ema_scope='frontend' if frontend_joint else 'none' if frozen else 'full_model'))
    if capacity:
        capacity_info = dict(mode='capacity', world_size=8, total_batch_size=total_batch_size,
                             content_supervision=args.content_supervision,
                             per_gpu_batch_size=total_batch_size // 8, training_scale=training_scale)
        if main_process:
            write_json(output / 'status.json', dict(status='running', **capacity_info))
        train_loader.set_epoch(0)
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(0)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            result = capacity_train_steps(model, raw_model, criterion, train_loader,
                                          optimizer, scaler, ema, device)
            torch.cuda.synchronize(device)
            rank_results = dist_utils.all_gather(result)
            if any(value != result for value in rank_results):
                raise RuntimeError(f'Capacity update counts differ across ranks: {rank_results}')
            peaks = dist_utils.all_gather(torch.cuda.max_memory_allocated(device) / 1024**2)
            if main_process:
                write_json(output / 'status.json', dict(status='completed', **capacity_info,
                           **result, peak_allocated_mib=max(peaks), peak_allocated_mib_by_rank=peaks))
        except Exception as error:
            if main_process:
                write_json(output / 'status.json', dict(status='failed', **capacity_info,
                           reason=f'{type(error).__name__}: {error}'))
            # Failed ranks must not wait at cleanup's barrier while peers are in backward.
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
            raise
        dist_utils.cleanup()
        return
    evaluator = cfg.evaluator

    def validate(epoch):
        stats, _ = evaluate(raw_model if frozen else ema.module, criterion, postprocessor,
                            val_loader, evaluator, device, epoch=epoch, use_wandb=False)
        return stats

    initial = validate(-1)
    initial_ap = initial['coco_eval_bbox'][0]
    initial_matches = initial_ap_matches_protocol(args.mode, initial_ap)
    if main_process:
        write_json(output / 'initial_metrics.json', initial)
        write_json(output / 'status.json', dict(status='training' if initial_matches else 'failed',
                   mode=args.mode, completed_epochs=0, optimizer_updates=0, initial_ap=initial_ap,
                   content_supervision=args.content_supervision,
                   total_batch_size=total_batch_size, per_gpu_batch_size=total_batch_size // 8,
                   reason=None if initial_matches else 'initial_ap_mismatch'))
    if not initial_matches:
        raise RuntimeError(f'Initial AP {initial_ap} differs from archived C {EXPECTED_AP}')
    total_actual = total_skipped = attempts = 0
    training_start = time.monotonic()
    best_ap = float('-inf')
    epoch = 0
    while frozen or epoch < epochs:
        start = time.monotonic()
        train_loader.set_epoch(epoch)
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        set_training_mode(model, frozen or frontend_joint)
        criterion.train()
        actual = skipped = batches = 0
        loss_sums = {}
        for step, (samples, targets) in enumerate(train_loader):
            if frozen and (total_actual >= args.max_updates or attempts >= 600):
                break
            samples = samples.to(device)
            targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                        for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                outputs = model(samples, targets=targets)
            with torch.cuda.amp.autocast(enabled=False):
                losses = criterion(criterion_inputs(outputs), targets, epoch=epoch,
                                   step=step, global_step=attempts)
                original_total_loss = sum(losses.values()).detach()
                loss = content_training_loss(losses, args.content_supervision)
                require_finite(loss, 'total_loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), .1)
            stepped = scaled_step(scaler, optimizer, ema, model)
            actual += int(stepped)
            skipped += int(not stepped)
            total_actual += int(stepped)
            total_skipped += int(not stepped)
            attempts += 1
            batches += 1
            for key, value in losses.items():
                loss_sums[key] = loss_sums.get(key, 0.0) + value.detach()
            if step % 50 == 0 and main_process:
                print(json.dumps(dict(epoch=epoch, step=step, loss=float(loss.detach()),
                      original_total_loss=float(original_total_loss),
                      content_supervision=args.content_supervision,
                      grad_norm=float(grad_norm), amp_scale=scaler.get_scale(),
                      optimizer_updated=stepped, optimizer_updates=total_actual)), flush=True)
            del outputs, losses, loss, original_total_loss
        counts = dist_utils.all_gather((total_actual, total_skipped, attempts))
        if len(set(counts)) != 1:
            raise RuntimeError(f'Optimizer update counts differ across ranks: {counts}')
        if not frozen and actual == 0:
            raise RuntimeError('Paired epoch produced no effective optimizer updates')
        done = total_actual >= args.max_updates if frozen else epoch + 1 == epochs
        exhausted = frozen and attempts >= 600 and not done
        # Frozen experiment performs its final full validation only once.
        if frozen and not (done or exhausted):
            epoch += 1
            continue
        stats = validate(epoch)
        ap = stats['coco_eval_bbox'][0]
        improved = ap > best_ap
        best_ap = max(best_ap, ap)
        extra = {}
        if frontend_joint:
            unchanged = True
            if main_process:
                try:
                    assert_frozen_g5_unchanged(raw_model, ema, frozen_g5_state)
                except RuntimeError as error:
                    print(str(error), flush=True)
                    unchanged = False
            flag = torch.tensor([int(unchanged)], device=device)
            torch.distributed.broadcast(flag, src=0)
            if not flag.item():
                raise RuntimeError('Frozen G5 model or EMA parameters or buffers changed')
            extra['frozen_g5_unchanged'] = True
        if frozen:
            # Every existing C parameter and buffer must be bitwise unchanged.
            unchanged = all(torch.equal(raw_model.state_dict()[key].detach().cpu(), value)
                            for key, value in frozen_state.items()) if main_process else True
            flag = torch.tensor([int(unchanged)], device=device)
            torch.distributed.broadcast(flag, src=0)
            if not flag.item():
                raise RuntimeError('Frozen C parameters or buffers changed')
            enabled = raw_model.frontend.content_enabled
            raw_model.frontend.content_enabled = False
            try:
                disabled = validate(epoch)
            finally:
                raw_model.frontend.content_enabled = enabled
            deviations = [abs(a-b) for a, b in zip(initial['coco_eval_bbox'], disabled['coco_eval_bbox'])]
            if len(deviations) != 12:
                raise ValueError('Expected all 12 COCO bbox metrics')
            extra = dict(disabled_metrics=disabled, disabled_max_metric_deviation=max(deviations))
        averages = dist_utils.reduce_dict({key: value / batches for key, value in loss_sums.items()})
        record = dict(mode=args.mode, epoch=epoch, completed_epochs=epoch+1, metrics=stats,
                      content_supervision=args.content_supervision,
                      initial_ap=initial_ap, best_ap=best_ap,
                      actual_updates=total_actual if frozen else actual,
                      skipped_updates=total_skipped if frozen else skipped,
                      total_actual_updates=total_actual,
                      total_skipped_updates=total_skipped, attempted_updates=attempts,
                      ema_updates=ema.updates,
                      elapsed_seconds=time.monotonic()-(training_start if frozen else start),
                      **extra, **{f'loss/{key}': float(value) for key, value in averages.items()})
        if main_process:
            state = dict(model=raw_model.state_dict(), optimizer=optimizer.state_dict(),
                         scaler=scaler.state_dict(), epoch=epoch, last_epoch=epoch,
                         completed_epochs=epoch+1, optimizer_updates=total_actual, args=vars(args),
                         initial_metrics=initial, metrics=stats, **extra)
            if not frozen:
                state['ema'] = ema.state_dict()
            torch.save(state, output / 'last.pth')
            if not frozen and improved:
                torch.save(state, output / 'best.pth')
            with (output / 'metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(record, allow_nan=False) + '\n')
            status = 'failed' if exhausted else 'completed' if done else 'training'
            write_json(output / 'status.json', dict(status=status, mode=args.mode,
                       content_supervision=args.content_supervision,
                       total_batch_size=total_batch_size, per_gpu_batch_size=total_batch_size // 8,
                       completed_epochs=epoch+1, optimizer_updates=total_actual,
                       skipped_updates=total_skipped, attempted_updates=attempts,
                       initial_ap=initial_ap, best_ap=best_ap, metrics=stats,
                       reason='attempt_limit_exceeded' if exhausted else None, **extra))
            print(json.dumps(record, allow_nan=False), flush=True)
        if exhausted:
            raise RuntimeError('Frozen probe did not reach target within 600 attempted updates')
        if done:
            break
        epoch += 1
    dist_utils.cleanup()


if __name__ == '__main__':
    main()
