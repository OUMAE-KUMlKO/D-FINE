#!/usr/bin/env python3
"""Continue a complete pooled checkpoint at lower LR without resetting training state."""
import argparse
import json
import random
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.core import YAMLConfig
from src.misc import dist_utils
from src.solver.det_engine import evaluate, train_one_epoch
from tools.query_boundary_point_content import install_boundary_point_content
from tools.train_boundary_query import write_json
from tools.train_query_boundary_content_full80 import BoundaryContentSolver, POLICY, cleanup
from tools.train_query_full80 import validate_protocol

ROLE = 'pooled_content_full_state_low_lr_continuation'
UPDATES_PER_EPOCH = 404
METRIC_TOLERANCE = 1e-8


def optimizer_steps(state):
    entries = state.get('state', {})
    steps = [int(value['step']) for value in entries.values() if 'step' in value]
    if not steps or len(steps) != len(entries) or min(steps) != max(steps):
        raise ValueError('Optimizer update counters are inconsistent')
    return steps[0]


def resume_metadata(state, epochs=8):
    completed = state.get('completed_epochs')
    required = ('model', 'ema', 'optimizer', 'scaler', 'lr_scheduler', 'lr_warmup_scheduler')
    if (epochs <= 0 or completed not in (73, 80, 88)
            or state.get('last_epoch') != completed-1 or state.get('epoch') != completed-1
            or state.get('aggregation_order') != 'pooled' or state.get('stage2_rollback') is not False
            or any(not isinstance(state.get(key), dict) or not state[key] for key in required)):
        raise ValueError('Expected a complete pooled epoch73/80/88 checkpoint without rollback')
    model, ema = state['model'], state['ema']
    if (len(model) != 1292 or sum(k.startswith('boundary_content.head.') for k in model) != 12
            or sum(k.startswith('boundary_content.point_head.') for k in model) != 8
            or not isinstance(ema.get('module'), dict) or model.keys() != ema['module'].keys()
            or ema.get('updates') != completed*UPDATES_PER_EPOCH):
        raise ValueError('Expected all1292 pooled tensors and continuous source EMA history')
    steps = optimizer_steps(state['optimizer'])
    if (steps != state.get('optimizer_updates') or steps+state.get('skipped_updates', -1) != ema['updates']
            or state.get('ema_updates') != ema['updates']):
        raise ValueError('Source optimizer/AMP/EMA counters disagree')
    warmup = state['lr_warmup_scheduler']
    if warmup.get('warmup_duration') != 500 or warmup.get('last_step', -1) < 500:
        raise ValueError('Source warmup must already be complete')
    references = {component: state.get(key, {}).get('coco_eval_bbox')
                  for component, key in (('raw', 'raw_metrics'), ('ema', 'metrics'))}
    if any(not isinstance(values, list) or len(values) != 12
           or not all(bool(torch.isfinite(torch.tensor(value))) for value in values)
           for values in references.values()):
        raise ValueError('Expected separate twelve-metric raw and EMA references')
    return dict(source_completed_epochs=completed, start_epoch=completed, end_epoch=completed+epochs,
        continuation_epochs=epochs, optimizer_updates=steps, skipped_updates=state['skipped_updates'],
        ema_updates=ema['updates'], scaler_scale=state['scaler'].get('scale'),
        scheduler_last_epoch=state['lr_scheduler'].get('last_epoch'),
        warmup_last_step=warmup['last_step'], reference_metrics=references,
        source_contains_rng='rng_state_by_rank' in state)


def assert_same_state(actual, expected, label):
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or not torch.equal(actual.detach().cpu(), expected.detach().cpu()):
            raise ValueError(f'{label} differs from source')
    elif isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f'{label} keys differ from source')
        for key in expected:
            assert_same_state(actual[key], expected[key], f'{label}.{key}')
    elif isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            raise ValueError(f'{label} sequence differs from source')
        for index, value in enumerate(expected):
            assert_same_state(actual[index], value, f'{label}.{index}')
    elif actual != expected:
        raise ValueError(f'{label} differs from source')


def apply_learning_rate_factor(optimizer, scheduler, warmup, factor=.1):
    rates = [group['lr'] for group in optimizer.param_groups]
    if (factor != .1 or not warmup.finished() or set(rates) != {1.25e-5, 2.5e-4}
            or scheduler.base_lrs != [group['initial_lr'] for group in optimizer.param_groups]):
        raise ValueError('Expected original restored learning rates, finished warmup and factor0.1')
    for group in optimizer.param_groups:
        group['lr'] *= factor
        group['initial_lr'] *= factor
    scheduler.base_lrs = [value*factor for value in scheduler.base_lrs]
    scheduler._last_lr = [value*factor for value in scheduler._last_lr]
    warmup.warmup_end_values = [value*factor for value in warmup.warmup_end_values]
    return [group['lr'] for group in optimizer.param_groups]


def build_resume_config(config, source_checkpoint, epochs=8):
    state = torch.load(str(source_checkpoint), map_location='cpu', weights_only=False)
    info = resume_metadata(state, epochs)
    cfg = YAMLConfig(str(config))
    original_epochs = cfg.epochs
    cfg.epochs = 80
    try:
        validate_protocol(cfg, 'sampling')
    finally:
        cfg.epochs = original_epochs
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    cfg.yaml_cfg['DFINECriterion']['log_ddf_diagnostics'] = True
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        bridge = install_boundary_point_content(cfg.model)
    bridge.point_head.aggregation_order = 'pooled'
    cfg.model.load_state_dict(state['model'], strict=True)
    assert_same_state(cfg.model.state_dict(), state['model'], 'initial raw')
    for key, value in dict(resume=str(Path(source_checkpoint).resolve()), epochs=info['end_epoch']).items():
        setattr(cfg, key, value)
        cfg.yaml_cfg[key] = value
    return cfg, info


def capture_rank_rng(solver):
    return dict(rank=dist_utils.get_rank(), python=random.getstate(), numpy=np.random.get_state(),
        torch_cpu=torch.get_rng_state(),
        torch_cuda=torch.cuda.get_rng_state(solver.device).cpu()
            if torch.device(solver.device).type == 'cuda' else None,
        train_loader_generator=solver.train_dataloader.generator.get_state(),
        val_loader_generator=solver.val_dataloader.generator.get_state())


class PooledContentContinuation(BoundaryContentSolver):
    def load_resume_state(self, path):
        state = torch.load(path, map_location='cpu', weights_only=False)
        self.resume_info = resume_metadata(state, self.cfg.epochs-state['completed_epochs'])
        self.source_checkpoint = str(Path(path).resolve())
        self.load_state_dict(state)
        for key in ('model', 'ema', 'optimizer', 'scaler', 'lr_scheduler', 'lr_warmup_scheduler'):
            module = dist_utils.de_parallel(getattr(self, key))
            assert_same_state(module.state_dict(), state[key], f'restored {key}')
        if self.last_epoch != self.resume_info['start_epoch']-1:
            raise ValueError('Source internal epoch was not restored')
        return self.resume_info

    def evaluate_components(self, epoch):
        metrics = {}
        for name, model in (('raw', dist_utils.de_parallel(self.model)), ('ema', self.ema.module)):
            parameters = list(model.parameters())
            flags = [parameter.requires_grad for parameter in parameters]
            try:
                model.requires_grad_(False)
                metrics[name], _ = evaluate(model, self.criterion, self.postprocessor,
                    self.val_dataloader, self.evaluator, self.device, epoch, use_wandb=False)
            finally:
                for parameter, flag in zip(parameters, flags): parameter.requires_grad_(flag)
            values = metrics[name]['coco_eval_bbox']
            if len(values) != 12 or not all(bool(torch.isfinite(torch.tensor(value))) for value in values):
                raise RuntimeError('Expected twelve finite raw/EMA validation metrics')
        return metrics

    def continue_training(self, lr_factor=.1):
        self.train()  # Full-state restore and native original-LR validation precede scaling.
        info = self.resume_info
        for model in (dist_utils.de_parallel(self.model), self.ema.module):
            bridge = model.boundary_content
            if not bridge.enabled or not bridge.point_enabled or bridge.point_head.aggregation_order != 'pooled':
                raise ValueError('Both restored raw and EMA must keep pooled content enabled')
        if len(self.train_dataloader) != UPDATES_PER_EPOCH or len(self.val_dataloader.dataset) != 548:
            raise ValueError('Expected original404 train batches and548 validation images')
        self.learning_rate_factor = lr_factor
        rates = apply_learning_rate_factor(self.optimizer, self.lr_scheduler, self.lr_warmup_scheduler, lr_factor)
        initial = self.evaluate_components(self.last_epoch)
        deviations = {key: max(abs(actual-expected) for actual, expected in
            zip(initial[key]['coco_eval_bbox'], reference)) for key, reference in info['reference_metrics'].items()}
        passed = all(dist_utils.all_gather(all(value <= METRIC_TOLERANCE for value in deviations.values())))
        protocol = dict(POLICY, method=ROLE, epochs=info['end_epoch'],
            continuation_epochs=info['continuation_epochs'], source_checkpoint=self.source_checkpoint,
            source_completed_epochs=info['source_completed_epochs'], aggregation_order='pooled',
            learning_rate_factor=lr_factor, learning_rates=rates, stage2_rollback=False,
            full_state_resume=True, optimizer_ema_scaler_schedulers_restored=True,
            warmup_restarted=False, bn_reinitialized=False, augmentation_restarted=False,
            trained_detector_checkpoint=self.source_checkpoint, model_definition_source=str(ROOT),
            source_contains_rng=info['source_contains_rng'], source_rng_restored=False,
            rng='Seed0 data stream rebuilt; not an exact stochastic continuation',
            saved_rng='rank process and loader generators; worker states are not captured')
        if dist_utils.is_main_process():
            write_json(self.output_dir/'initial_validation.json', dict(passed=passed, components=initial,
                max_metric_deviations=deviations, metric_tolerance=METRIC_TOLERANCE,
                full_state_restored_exactly=True, restored=info, learning_rates=rates))
            write_json(self.output_dir/'provenance.json', protocol)
            write_json(self.output_dir/'gradient_protocol.json', protocol)
            write_json(self.output_dir/'status.json', dict(status='training' if passed else 'failed',
                completed_epochs=info['start_epoch'], continued_epochs=0, initial_validation_passed=passed,
                optimizer_updates=info['optimizer_updates'], skipped_updates=info['skipped_updates'],
                ema_updates=self.ema.updates, learning_rates=rates))
        if not passed:
            raise RuntimeError('Restored raw/EMA twelve-metric references failed to reproduce')
        dist_utils.setup_seed(0)
        self.run_epochs(initial, rates)

    def save_checkpoints(self, record, filenames):
        rng = dist_utils.all_gather(capture_rank_rng(self))
        if dist_utils.is_main_process():
            state = self.state_dict()
            state.update(record, checkpoint_role=ROLE, source_checkpoint=self.source_checkpoint,
                source_completed_epochs=self.resume_info['source_completed_epochs'],
                rng_state_by_rank=rng, model_definition_source=str(ROOT))
            for filename in filenames: torch.save(state, self.output_dir/filename)

    def run_epochs(self, initial, rates):
        info = self.resume_info
        start, end = info['start_epoch'], info['end_epoch']
        best = {key: values['coco_eval_bbox'][0] for key, values in initial.items()}
        best_paths = {key: str(self.output_dir/f'best_{key}.pth') for key in best}
        common = dict(aggregation_order='pooled', stage2_rollback=False,
            learning_rate_factor=self.learning_rate_factor, learning_rates=rates)
        self.save_checkpoints(dict(common, epoch=start-1, completed_epochs=start, continued_epochs=0,
            metrics=initial['ema'], raw_metrics=initial['raw'], best_ap_including_source=dict(best),
            best_checkpoints=best_paths, optimizer_updates=info['optimizer_updates'],
            skipped_updates=info['skipped_updates'], ema_updates=info['ema_updates']),
            ['best_raw.pth', 'best_ema.pth'])
        updates = skips = attempted = 0
        started = time.monotonic()
        for epoch in range(start, end):
            if self.last_epoch != epoch-1:
                raise RuntimeError('Continuation epoch lost continuity')
            self.train_dataloader.set_epoch(epoch)
            self.train_dataloader.sampler.set_epoch(epoch)
            stats = train_one_epoch(self.model, self.criterion, self.train_dataloader, self.optimizer,
                self.device, epoch, epochs=end, use_wandb=False, max_norm=self.cfg.clip_max_norm,
                print_freq=self.cfg.print_freq, ema=self.ema, scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler, writer=self.writer,
                output_dir=self.output_dir, log_optimizer_updates=True)
            if stats['optimizer_updates']+stats['optimizer_skipped_steps'] != UPDATES_PER_EPOCH:
                raise RuntimeError('Unexpected epoch update budget')
            updates += stats['optimizer_updates']
            skips += stats['optimizer_skipped_steps']
            attempted += UPDATES_PER_EPOCH
            self.lr_scheduler.step()
            self.last_epoch = epoch
            if ([group['lr'] for group in self.optimizer.param_groups] != rates
                    or self.ema.updates != info['ema_updates']+attempted
                    or self.successful_updates != updates
                    or optimizer_steps(self.optimizer.state_dict()) != info['optimizer_updates']+updates):
                raise RuntimeError('Learning rate or optimizer/EMA history lost continuity')
            metrics = self.evaluate_components(epoch)
            improved = {key: metrics[key]['coco_eval_bbox'][0] > best[key] for key in best}
            for key in best:
                if improved[key]: best[key] = metrics[key]['coco_eval_bbox'][0]
            record = dict(common, epoch=epoch, data_epoch=epoch, completed_epochs=epoch+1,
                continued_epochs=epoch+1-start, native_last_epoch=self.last_epoch,
                metrics=metrics['ema'], raw_metrics=metrics['raw'],
                best_ap_including_source=dict(best), best_checkpoints=best_paths,
                optimizer_updates=info['optimizer_updates']+updates,
                skipped_updates=info['skipped_updates']+skips,
                attempted_updates=info['ema_updates']+attempted, ema_updates=self.ema.updates,
                continuation_optimizer_updates=updates, continuation_skipped_updates=skips,
                train=stats, elapsed_seconds=time.monotonic()-started)
            filenames = [f'checkpoint_epoch{epoch+1:04d}.pth', 'last.pth']
            filenames += [f'best_{key}.pth' for key in best if improved[key]]
            self.save_checkpoints(record, filenames)
            if dist_utils.is_main_process():
                with (self.output_dir/'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record, allow_nan=False)+'\n')
                write_json(self.output_dir/'status.json', dict(record,
                    status='completed' if epoch == end-1 else 'training'))
            torch.distributed.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--source-checkpoint', required=True)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--lr-factor', type=float, choices=(.1,), default=.1)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    if args.epochs <= 0:
        raise ValueError('Continuation epochs must be positive')
    dist_utils.setup_distributed(seed=0)
    output = Path(args.output_dir).resolve()
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Expected one complete eight-GPU node')
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            write_json(output/'status.json', dict(status='restoring'))
        torch.distributed.barrier()
        cfg, _info = build_resume_config(args.config, args.source_checkpoint, args.epochs)
        for key, value in dict(device='cuda', seed=0, output_dir=str(output),
                               summary_dir=str(output/'summary')).items():
            setattr(cfg, key, value)
            cfg.yaml_cfg[key] = value
        if dist_utils.is_main_process():
            (output/'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
        PooledContentContinuation(cfg).continue_training(args.lr_factor)
    except BaseException as error:
        failed = True
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=True)
            write_json(output/'failure.json', dict(error=f'{type(error).__name__}: {error}'))
        raise
    finally:
        cleanup(failed)


if __name__ == '__main__':
    main()
