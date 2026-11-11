#!/usr/bin/env python3
"""Paired 80-epoch scratch training, only in the frozen archived G5 runtime.

The archive's DetSolver.fit owns stage transitions, full-state rollback, native
best/last checkpoints and epoch progress. This entry adapts AMP training steps
and adds compact paired-experiment metrics; it never loads a detector checkpoint.
"""

import argparse
from contextlib import contextmanager
import inspect
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.misc import dist_utils
from src.solver import det_solver as solver_module
from src.solver.det_solver import DetSolver
from tools.train_boundary_query import criterion_inputs, guard_raw_losses, require_finite, scaled_step, write_json


def build_seeded_model(cfg):
    # Only CPU initialization is isolated; leave each rank's CUDA RNG untouched.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        return cfg.model


def validate_optimizer(model, optimizer):
    named = {id(p): (name, p) for name, p in dist_utils.de_parallel(model).named_parameters()
             if p.requires_grad}
    assigned = [id(p) for group in optimizer.param_groups for p in group['params']]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(named):
        raise ValueError('Every trainable parameter must enter the original optimizer exactly once')
    for group in optimizer.param_groups:
        lr = group.get('initial_lr', group['lr'])
        for parameter in group['params']:
            name = named[id(parameter)][0]
            expected = 1.25e-5 if name.startswith('backbone.') else 2.5e-4
            if lr != expected:
                raise ValueError(f'Unexpected scratch learning rate for {name}: {lr}, expected {expected}')


def train_one_epoch(model, criterion, data_loader, optimizer, device, epoch,
                    use_wandb=False, max_norm=0, **kwargs):
    """Native fit-compatible AMP step with FP32 losses and real-update EMA."""
    model.train()
    criterion.train()
    scaler, ema = kwargs['scaler'], kwargs['ema']
    warmup = kwargs.get('lr_warmup_scheduler')
    loss_sums = {}
    actual = skipped = 0
    started = time.monotonic()
    for step, (samples, targets) in enumerate(data_loader):
        samples = samples.to(device)
        targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                    for key, value in target.items()} for target in targets]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            outputs = model(samples, targets=targets)
        with torch.autocast(device_type=device.type, enabled=False):
            losses = criterion(criterion_inputs(outputs), targets, epoch=epoch, step=step,
                               global_step=epoch * len(data_loader) + step, epoch_step=len(data_loader))
            loss = sum(losses.values())
            require_finite(loss, 'total_loss')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm) if max_norm > 0 else None
        stepped = scaled_step(scaler, optimizer, ema, model)
        actual += int(stepped)
        skipped += int(not stepped)
        # Preserve the original per-batch warmup clock, including overflow skips.
        if warmup is not None:
            warmup.step()
        for key, value in losses.items():
            loss_sums[key] = loss_sums.get(key, 0.) + value.detach()
        if step % kwargs.get('print_freq', 50) == 0 and dist_utils.is_main_process():
            print(json.dumps(dict(epoch=epoch, step=step, steps=len(data_loader),
                  loss=float(loss.detach()), grad_norm=float(grad_norm) if grad_norm is not None else None,
                  amp_scale=scaler.get_scale(), optimizer_updated=stepped,
                  lr=[group['lr'] for group in optimizer.param_groups])), flush=True)
    updates = dist_utils.all_gather((actual, skipped))
    if len(set(updates)) != 1 or actual == 0:
        raise RuntimeError(f'Invalid optimizer update counts across ranks: {updates}')
    averages = dist_utils.reduce_dict({key: value / len(data_loader) for key, value in loss_sums.items()})
    stats = {key: float(value) for key, value in averages.items()}
    stats.update(loss=sum(stats.values()), lr=optimizer.param_groups[0]['lr'],
                 optimizer_updates=actual, optimizer_skipped_steps=skipped,
                 amp_scale=scaler.get_scale(), elapsed_seconds=time.monotonic() - started)
    return stats


class ScratchSolver(DetSolver):
    def train(self):
        super().train()
        validate_optimizer(self.model, self.optimizer)
        if self.train_dataloader.collate_fn.stop_epoch != 72:
            raise ValueError('The original strong-augmentation/multiscale stop epoch must be 72')
        if len(self.train_dataloader.dataset) != 6471 or len(self.val_dataloader.dataset) != 548:
            raise ValueError('Expected the fixed 6471 train / 548 val split')
        if self.ema.decay != .9999 or self.ema.warmups != 1000:
            raise ValueError('Expected original EMA decay .9999 and warmups 1000')
        if self.lr_warmup_scheduler.warmup_duration != 500 or list(self.lr_scheduler.milestones) != [500]:
            raise ValueError('Expected original warmup 500 and MultiStep milestone 500')
        guard_raw_losses(getattr(self.criterion, 'base_criterion', self.criterion))
        rank = dist_utils.get_rank()
        for loader, offset in ((self.train_dataloader, 0), (self.val_dataloader, 100000)):
            loader.generator = torch.Generator().manual_seed(self.cfg.seed + offset + rank)
            if isinstance(loader.sampler, torch.utils.data.RandomSampler):
                loader.sampler.generator = loader.generator
            if isinstance(loader.sampler, torch.utils.data.DistributedSampler):
                loader.sampler.seed = self.cfg.seed + offset

    def load_resume_state(self, path):
        # Called only by the archived stage protocol; no entry-level resume/tuning.
        before = self.last_epoch
        result = super().load_resume_state(path)
        event = dict(outer_epoch=self.train_dataloader.epoch, internal_epoch_before=before,
                     restored_epoch=self.last_epoch, checkpoint=str(path),
                     ema_updates=self.ema.updates, ema_decay_attribute=self.ema.decay,
                     lr=[group['lr'] for group in self.optimizer.param_groups],
                     warmup_last_step=self.lr_warmup_scheduler.last_step,
                     scheduler_last_epoch=self.lr_scheduler.last_epoch)
        if dist_utils.is_main_process():
            with (self.output_dir / 'stage_reload_events.jsonl').open('a') as stream:
                stream.write(json.dumps(event, allow_nan=False) + '\n')
        return result


def record_epoch(solver, epoch, metrics, train_stats, best_ap):
    """Record the evaluated state before native fit can roll it back."""
    ap = metrics['coco_eval_bbox'][0]
    improved = ap > best_ap
    best_ap = max(best_ap, ap)
    solver.actual_optimizer_updates = getattr(solver, 'actual_optimizer_updates', 0) + train_stats.get('optimizer_updates', 0)
    solver.skipped_optimizer_updates = getattr(solver, 'skipped_optimizer_updates', 0) + train_stats.get('optimizer_skipped_steps', 0)
    record = dict(epoch=epoch, completed_epochs=epoch + 1, metrics=metrics, best_ap=best_ap,
                  actual_updates=train_stats.get('optimizer_updates', 0),
                  skipped_updates=train_stats.get('optimizer_skipped_steps', 0),
                  total_optimizer_updates=solver.actual_optimizer_updates,
                  total_skipped_updates=solver.skipped_optimizer_updates,
                  ema_updates=solver.ema.updates, train=train_stats,
                  **{f'loss/{key}': value for key, value in train_stats.items() if key.startswith('loss_')})
    if dist_utils.is_main_process():
        if improved:
            state = solver.state_dict()
            state.update(epoch=epoch, last_epoch=epoch, completed_epochs=epoch + 1, metrics=metrics)
            torch.save(state, solver.output_dir / 'best.pth')
        with (solver.output_dir / 'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
        write_json(solver.output_dir / 'status.json', dict(status='training', completed_epochs=epoch + 1,
                   best_ap=best_ap, optimizer_updates=solver.actual_optimizer_updates,
                   ema_updates=solver.ema.updates))
    return best_ap


@contextmanager
def native_adapters(solver):
    """Keep the archive's fit intact; replace only its step/recording callables."""
    original_train, original_eval, original_stats = solver_module.train_one_epoch, solver_module.evaluate, solver_module.stats
    train_stats = {}
    best_ap = float('-inf')

    def train(*args, **kwargs):
        result = train_one_epoch(*args, **kwargs)
        train_stats.clear()
        train_stats.update(result)
        return result

    def evaluate(*args, **kwargs):
        nonlocal best_ap
        result = original_eval(*args, **kwargs)
        epoch = kwargs.get('epoch', args[6] if len(args) > 6 else None)
        best_ap = record_epoch(solver, epoch, result[0], train_stats, best_ap)
        return result

    def parameter_stats(cfg):
        # Native FLOPs profiling constructs synthetic inputs and consumes RNG.
        count = sum(p.numel() for p in cfg.model.parameters() if p.requires_grad)
        return count, {'trainable_parameters': count, 'profiling': 'omitted for paired RNG stability'}

    solver_module.train_one_epoch, solver_module.evaluate, solver_module.stats = train, evaluate, parameter_stats
    try:
        yield
    finally:
        solver_module.train_one_epoch, solver_module.evaluate, solver_module.stats = original_train, original_eval, original_stats


def main():
    from src.core import YAMLConfig
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if 'self.last_epoch = epoch' not in inspect.getsource(DetSolver.fit):
        raise RuntimeError('Run this entry in the frozen archived runtime with the corrected native DetSolver.fit')
    dist_utils.setup_distributed(seed=args.seed)
    if args.seed != 0 or dist_utils.get_world_size() != 8:
        raise ValueError('The scratch pair requires seed 0 and exactly 8 GPU processes')
    output = Path(args.output_dir)
    if dist_utils.is_main_process():
        output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    cfg = YAMLConfig(args.config, output_dir=str(output), summary_dir=str(output / 'summary'),
                     device='cuda', seed=args.seed)
    if cfg.epochs != 80 or cfg.yaml_cfg['train_dataloader']['total_batch_size'] != 32:
        raise ValueError('Expected the original 80 epochs and total batch size 32')
    if cfg.resume or cfg.tuning or cfg.last_epoch != -1:
        raise ValueError('Scratch training must not load a detector checkpoint or resume state')
    if not cfg.yaml_cfg['HGNetv2'].get('pretrained', False):
        raise ValueError('Scratch training requires backbone pretraining')
    if cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0:
        raise ValueError('DDF must be off')
    if cfg.yaml_cfg['optimizer']['type'] != 'AdamW' or cfg.yaml_cfg['optimizer']['lr'] != 2.5e-4:
        raise ValueError('Use the original configured AdamW optimizer')
    if not cfg.yaml_cfg.get('use_amp') or not cfg.yaml_cfg.get('use_ema'):
        raise ValueError('The scratch protocol requires AMP and EMA')
    build_seeded_model(cfg)
    cfg._scaler = torch.cuda.amp.GradScaler(init_scale=1024)
    cfg.yaml_cfg.setdefault('scaler', {})['init_scale'] = 1024
    solver = ScratchSolver(cfg)
    if dist_utils.is_main_process():
        (output / 'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
        write_json(output / 'provenance.json', dict(source=str(ROOT), detector_checkpoint=None,
                   backbone=cfg.yaml_cfg['HGNetv2'], model_init_seed=0, seed=args.seed,
                   epochs=80, world_size=8, total_batch_size=32, optimizer=cfg.yaml_cfg['optimizer'],
                   ema_decay=.9999, ema_warmups=1000, warmup_steps=500, lr_milestones=[500],
                   amp_init_scale=1024, criterion_fp32=True, native_stage_protocol=True,
                   ema_decay_semantics='Original decay_fn captures constructor decay; stage decay attributes preserved'))
        write_json(output / 'status.json', dict(status='training', completed_epochs=0))
    try:
        with native_adapters(solver):
            solver.fit()
        if dist_utils.is_main_process():
            status = json.loads((output / 'status.json').read_text())
            if status['completed_epochs'] != 80 or solver.last_epoch != 79:
                raise RuntimeError('Native training did not finish all 80 outer epochs')
            status['status'] = 'completed'
            write_json(output / 'status.json', status)
    except Exception as error:
        if dist_utils.is_main_process():
            status = json.loads((output / 'status.json').read_text())
            status.update(status='failed', error=str(error))
            write_json(output / 'status.json', status)
        raise
    finally:
        dist_utils.cleanup()


if __name__ == '__main__':
    main()
