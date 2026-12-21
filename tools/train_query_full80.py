#!/usr/bin/env python3
"""Fresh 80-epoch sampling/V256 training with the native G5 stage protocol."""
import argparse
from contextlib import contextmanager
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
from tools.train_boundary_query import criterion_inputs, guard_raw_losses, write_json

INITIALIZATION_ROLE = 'backbone_only_random_detector_initialization'
EVALUATED_ROLE = 'full80_evaluated_model_not_resume_state'


def validate_protocol(cfg, variant):
    """Reject continuation runs and accidental changes to the agreed pair."""
    data = cfg.yaml_cfg
    if variant not in ('sampling', 'v256'):
        raise ValueError('Expected variant sampling or v256')
    if cfg.resume is not None or cfg.tuning is not None or cfg.last_epoch != -1:
        raise ValueError('Fresh training forbids resume/tuning and requires last_epoch=-1')
    if cfg.epochs != 80 or data.get('seed', 0) != 0:
        raise ValueError('Expected 80 epochs and seed 0')
    if (data['train_dataloader']['total_batch_size'] != 16
            or data['val_dataloader']['total_batch_size'] != 32):
        raise ValueError('Expected total train/validation batch sizes 16/32')
    if data['DFINECriterion']['weight_dict']['loss_ddf'] != 0:
        raise ValueError('DDF must be off')
    transformer = data['DFINETransformer']
    if (transformer['num_queries'] != 300 or transformer['num_layers'] != 6
            or transformer['num_points'] != [3, 6, 3]):
        raise ValueError('Expected the original six-layer 300-query G5 decoder')
    frontend = data['DFINEBoundaryScore']
    if (data['model'] != 'DFINEBoundaryScore' or not frontend['use_boundary_score']
            or frontend['query_pool_size'] != 1200 or frontend.get('query_conditioned', False)
            or frontend.get('selection_penalty', 0) != 0):
        raise ValueError('Expected the original boundary-score frontend and selection')
    if variant == 'sampling':
        if (not frontend.get('first_sampling') or frontend.get('first_sampling_max_pixels') != 2.
                or frontend.get('use_query_content', False) or frontend.get('content_attention', False)):
            raise ValueError('Sampling requires the bounded first sampling head and no content head')
    elif (frontend.get('first_sampling', False) or not frontend.get('use_query_content')
          or not frontend.get('content_attention')
          or frontend.get('content_attention_value_source') != 'feature'
          or frontend.get('content_attention_fixed_mass') is not None
          or frontend.get('detach_content_evidence', True)
          or frontend.get('content_query_conditioned', False)
          or frontend.get('content_spatial_mode', 'none') != 'none'
          or frontend.get('content_spatial_residual', False)):
        raise ValueError('V256 requires the original feature-value content attention configuration')
    optimizer = data['optimizer']
    if (optimizer['type'] != 'AdamW' or optimizer['lr'] != 2.5e-4
            or optimizer['weight_decay'] != 1.25e-4):
        raise ValueError('Expected original AdamW lr=2.5e-4 and weight_decay=1.25e-4')
    if not all(data.get(key) for key in ('use_amp', 'use_ema', 'sync_bn')):
        raise ValueError('Expected native AMP, EMA and SyncBatchNorm')
    if (data['ema']['decay'] != .9999 or data['ema']['warmups'] != 1000
            or data['lr_warmup_scheduler']['warmup_duration'] != 500
            or data['lr_scheduler']['type'] != 'MultiStepLR'
            or data['lr_scheduler']['milestones'] != [500]
            or data['scaler']['init_scale'] != 256):
        raise ValueError('Expected native EMA/warmup/scheduler and AMP initial scale 256')


def build_fresh_model(config, initialization, variant):
    """Strictly load a zero-update model with only its backbone pretrained."""
    from src.core import YAMLConfig

    cfg = YAMLConfig(str(config))
    validate_protocol(cfg, variant)
    initial = torch.load(initialization, map_location='cpu', weights_only=False)
    if (not isinstance(initial, dict) or initial.get('checkpoint_role') != INITIALIZATION_ROLE
            or initial.get('optimization_steps') != 0 or initial.get('seed') != 0
            or initial.get('variant') != variant or not isinstance(initial.get('model'), dict)
            or any(key in initial for key in ('ema', 'optimizer', 'scaler', 'lr_scheduler'))):
        raise ValueError('Expected a backbone-only random detector initialization, seed 0 and zero optimization steps')
    # The prepared full state already contains the backbone weights. Avoid downloads
    # and isolate extra head construction from each rank's training RNG stream.
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    cfg.yaml_cfg['DFINECriterion']['log_ddf_diagnostics'] = True
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = cfg.model
    model.load_state_dict(initial['model'], strict=True)
    provenance = dict(initialization=str(Path(initialization).resolve()),
                      checkpoint_role=initial['checkpoint_role'], variant=variant,
                      seed=0, optimization_steps=0, strict_load=True,
                      state_tensors=len(initial['model']), detector_checkpoint=None,
                      backbone_source=initial.get('backbone_pretrained',
                          initial.get('backbone_source', initial.get('backbone_checkpoint'))),
                      model_init_seed=0)
    return cfg, model, provenance


def criterion_fp32_inputs(module, args, kwargs):
    """Native AMP disables autocast for losses; also cast existing half outputs."""
    if args:
        args = (criterion_inputs(args[0]), *args[1:])
    elif 'outputs' in kwargs:
        kwargs = dict(kwargs, outputs=criterion_inputs(kwargs['outputs']))
    return args, kwargs


def validate_optimizer(model, optimizer):
    named = {id(parameter): name for name, parameter in dist_utils.de_parallel(model).named_parameters()
             if parameter.requires_grad}
    assigned = [id(parameter) for group in optimizer.param_groups for parameter in group['params']]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(named):
        raise ValueError('Every trainable parameter must enter the native optimizer exactly once')
    for group in optimizer.param_groups:
        for parameter in group['params']:
            name = named[id(parameter)]
            expected = 1.25e-5 if name.startswith('backbone.') else 2.5e-4
            if name.startswith('frontend.projection.') and group.get('c_projection'):
                expected=5e-5
            if group.get('initial_lr', group['lr']) != expected:
                raise ValueError(f'Unexpected native learning rate for {name}')


class Full80Solver(DetSolver):
    """Adapt input precision and RNG; retain native fit, train steps and rollback."""
    def train(self):
        super().train()
        validate_optimizer(self.model, self.optimizer)
        if len(self.train_dataloader.dataset) != 6471 or len(self.val_dataloader.dataset) != 548:
            raise ValueError('Expected fixed 6471 train / 548 validation split')
        if self.train_dataloader.collate_fn.stop_epoch != 72:
            raise ValueError('Expected the original strong augmentation stop epoch 72')
        if (self.ema.decay != .9999 or self.ema.warmups != 1000
                or self.lr_warmup_scheduler.warmup_duration != 500
                or list(self.lr_scheduler.milestones) != [500]):
            raise ValueError('Unexpected native EMA or scheduler state')
        self.criterion.register_forward_pre_hook(criterion_fp32_inputs, with_kwargs=True)
        guard_raw_losses(getattr(self.criterion, 'base_criterion', self.criterion))
        dist_utils.setup_seed(self.cfg.seed)
        rank = dist_utils.get_rank()
        for loader, offset in ((self.train_dataloader, 0), (self.val_dataloader, 100000)):
            loader.generator = torch.Generator().manual_seed(self.cfg.seed + offset + rank)
            if isinstance(loader.sampler, torch.utils.data.RandomSampler):
                loader.sampler.generator = loader.generator
            if isinstance(loader.sampler, torch.utils.data.DistributedSampler):
                loader.sampler.seed = self.cfg.seed + offset


@contextmanager
def native_adapters(solver):
    """Observe native calls and save evaluated states before any stage rollback."""
    original_train = solver_module.train_one_epoch
    original_eval = solver_module.evaluate
    original_stats = solver_module.stats
    train_stats = {}
    best_ap = float('-inf')
    total_updates = total_skipped = 0
    started = time.monotonic()

    def train(*args, **kwargs):
        result = original_train(*args, **kwargs)
        train_stats.clear()
        train_stats.update(result)
        return result

    def evaluate(*args, **kwargs):
        nonlocal best_ap, total_updates, total_skipped
        result = original_eval(*args, **kwargs)
        # Only fit's regular post-training validation supplies output_dir.
        if kwargs.get('output_dir') is None:
            return result
        epoch = kwargs.get('epoch', args[6] if len(args) > 6 else None)
        if epoch is None:
            raise RuntimeError('Native evaluation did not supply its outer epoch')
        metrics = result[0]
        if len(metrics['coco_eval_bbox']) != 12:
            raise ValueError('Expected all twelve COCO bbox metrics')
        ap = float(metrics['coco_eval_bbox'][0])
        improved = ap > best_ap
        best_ap = max(best_ap, ap)
        actual = train_stats['optimizer_updates']
        skipped = train_stats['optimizer_skipped_steps']
        total_updates += actual
        total_skipped += skipped
        solver.full80_completed_epochs = epoch + 1
        if dist_utils.is_main_process():
            evaluated = solver.output_dir / 'evaluated'
            evaluated.mkdir(exist_ok=True)
            state = dict(checkpoint_role=EVALUATED_ROLE,
                         model=dist_utils.de_parallel(solver.model).state_dict(),
                         ema=solver.ema.state_dict(), metrics=metrics,
                         epoch=epoch, completed_epochs=epoch + 1,
                         native_last_epoch=solver.last_epoch,
                         optimizer_updates=total_updates, optimizer_skipped_steps=total_skipped)
            torch.save(state, evaluated / 'last.pth')
            if improved:
                torch.save(state, evaluated / 'best.pth')
            record = dict(epoch=epoch, outer_epoch=epoch, completed_epochs=epoch + 1,
                          native_last_epoch=solver.last_epoch, metrics=metrics, ap=ap,
                          best_ap=best_ap, actual_updates=actual, skipped_updates=skipped,
                          total_optimizer_updates=total_updates, total_skipped_updates=total_skipped,
                          ema_updates=solver.ema.updates, train=dict(train_stats),
                          elapsed_seconds=time.monotonic() - started)
            with (solver.output_dir / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
            write_json(solver.output_dir / 'status.json', dict(
                status='training', epoch=epoch, outer_epoch=epoch, completed_epochs=epoch + 1,
                native_last_epoch=solver.last_epoch, ap=ap, best_ap=best_ap,
                optimizer_updates=total_updates, skipped_updates=total_skipped,
                ema_updates=solver.ema.updates, evaluated_checkpoint=str(evaluated / 'last.pth')))
        return result

    def parameter_stats(cfg):
        count = sum(parameter.numel() for parameter in cfg.model.parameters() if parameter.requires_grad)
        return count, {'trainable_parameters': count, 'profiling': 'omitted for paired RNG stability'}

    solver_module.train_one_epoch = train
    solver_module.evaluate = evaluate
    solver_module.stats = parameter_stats
    try:
        yield
    finally:
        solver_module.train_one_epoch = original_train
        solver_module.evaluate = original_eval
        solver_module.stats = original_stats


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--initialization', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--variant', required=True, choices=('sampling', 'v256'))
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.seed != 0:
        raise ValueError('The full 80-epoch pair requires seed 0')
    dist_utils.setup_distributed(seed=args.seed)
    if dist_utils.get_world_size() != 8:
        raise ValueError('The full 80-epoch pair requires exactly 8 GPU processes')
    output = Path(args.output_dir)
    if dist_utils.is_main_process():
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'status.json', dict(status='training', completed_epochs=0))
    torch.distributed.barrier()
    try:
        cfg, model, provenance = build_fresh_model(args.config, args.initialization, args.variant)
        for key, value in dict(output_dir=str(output), summary_dir=str(output / 'summary'),
                               device='cuda', seed=args.seed).items():
            setattr(cfg, key, value)
            cfg.yaml_cfg[key] = value
        solver = Full80Solver(cfg)
        if dist_utils.is_main_process():
            (output / 'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
            provenance.update(source=str(ROOT), epochs=80, world_size=8, total_batch_size=16,
                validation_total_batch_size=32, optimizer=cfg.yaml_cfg['optimizer'],
                ema_decay=.9999, ema_warmups=1000, warmup_steps=500, lr_milestones=[500],
                amp_init_scale=256, criterion_fp32=True, native_stage_protocol=True,
                native_bn_training=True, sync_bn=True,
                ema_update_semantics='Native EMA updates on every attempted batch, including AMP skips',
                ema_decay_semantics='Native decay_fn captures constructor decay; stage decay attributes preserved',
                evaluated_checkpoints='evaluated/last.pth and evaluated/best.pth are evaluation-only, not resume states',
                native_checkpoints='Native last.pth is stage1-only; best_stg1/2 retain native resume states')
            write_json(output / 'provenance.json', provenance)
        with native_adapters(solver):
            solver.fit()
        if getattr(solver, 'full80_completed_epochs', 0) != 80:
            raise RuntimeError('Native training did not evaluate all 80 outer epochs')
        if dist_utils.is_main_process():
            status = json.loads((output / 'status.json').read_text())
            status.update(status='completed', native_last_epoch_after_fit=solver.last_epoch)
            write_json(output / 'status.json', status)
    except Exception as error:
        if dist_utils.is_main_process():
            status = json.loads((output / 'status.json').read_text())
            status.update(status='failed', error=f'{type(error).__name__}: {error}')
            write_json(output / 'status.json', status)
        raise
    finally:
        dist_utils.cleanup()


if __name__ == '__main__':
    main()
