#!/usr/bin/env python3
"""Continue the completed full80 detector for forty low-LR epochs without rollback."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.misc import dist_utils
from src.solver.det_solver import DetSolver
from src.solver.det_engine import evaluate, train_one_epoch
from tools.evaluate_query_content_ablation import METRIC_TOLERANCE, metric_vector
from tools.train_boundary_query import guard_raw_losses, write_json
from tools.train_query_full80 import criterion_fp32_inputs, validate_optimizer, validate_protocol


def validate_resume_state(state):
    required = ('model', 'ema', 'optimizer', 'scaler', 'lr_scheduler', 'lr_warmup_scheduler')
    if (not isinstance(state, dict) or state.get('last_epoch') != 79
            or any(not isinstance(state.get(key), dict) or not state[key] for key in required)
            or not isinstance(state['ema'].get('module'), dict)
            or state['ema'].get('updates') != 32320):
        raise ValueError('Expected complete epoch79 model/EMA/optimizer/scaler/scheduler/warmup resume state')
    states = state['optimizer'].get('state', {})
    steps = [int(item['step']) for item in states.values() if 'step' in item]
    if (not steps or len(steps) != len(states) or min(steps) != max(steps)
            or not 0 < steps[0] <= state['ema']['updates']):
        raise ValueError('Expected consistent restored AdamW step counters')
    if (state['lr_warmup_scheduler'].get('last_step', -1) < 500
            or state['lr_warmup_scheduler'].get('warmup_duration') != 500):
        raise ValueError('Continuation must retain finished warmup')
    return dict(epoch=79, completed_epochs=80, ema_updates=state['ema']['updates'],
                optimizer_updates=steps[0], optimizer_state_count=len(states),
                skipped_updates=state['ema']['updates']-steps[0],
                scaler_scale=state['scaler'].get('scale'),
                scaler_growth_tracker=state['scaler'].get('_growth_tracker'),
                warmup_last_step=state['lr_warmup_scheduler']['last_step'],
                scheduler_last_epoch=state['lr_scheduler'].get('last_epoch'))


def reduce_learning_rates(optimizer, scheduler, warmup, factor=.1):
    """Change only LR values after restoring all optimizer/scheduler history."""
    if not warmup.finished():
        raise ValueError('Do not restart warmup when continuing epoch80')
    before = [group['lr'] for group in optimizer.param_groups]
    for group in optimizer.param_groups:
        group['lr'] *= factor
        group['initial_lr'] *= factor
    scheduler.base_lrs = [value*factor for value in scheduler.base_lrs]
    scheduler._last_lr = [value*factor for value in scheduler.get_last_lr()]
    warmup.warmup_end_values = [value*factor for value in warmup.warmup_end_values]
    return dict(factor=factor, before=before,
                after=[group['lr'] for group in optimizer.param_groups])


def load_references(ema_path, raw_path):
    reports = [json.loads(Path(path).read_text()) for path in (ema_path, raw_path)]
    for report, component in zip(reports, ('ema.module', 'model')):
        if (report.get('passed') is not True
                or report.get('checkpoint_load', {}).get('component') != component
                or report['checkpoint_load'].get('epoch') != 79
                or report.get('precision') != 'FP32'
                or report.get('world_size') != 8 or report.get('total_batch_size') != 32):
            raise ValueError('Expected verified epoch79 FP32 EMA/raw reference reports')
        metric_vector(report['enabled_metrics'])
    if Path(reports[0]['checkpoint']).resolve() != Path(reports[1]['checkpoint']).resolve():
        raise ValueError('EMA and raw references must use the same evaluated checkpoint')
    return dict(ema=reports[0]['enabled_metrics'], raw=reports[1]['enabled_metrics'])


class ContinuationSolver(DetSolver):
    def load_resume_state(self, path):
        state = torch.load(path, map_location='cpu', weights_only=False)
        self.resume_metadata = validate_resume_state(state)
        self.load_state_dict(state)
        return self.resume_metadata

    def train(self):
        super().train()
        validate_optimizer(self.model, self.optimizer)
        if (self.last_epoch != 79 or self.cfg.epochs != 120
                or len(self.train_dataloader.dataset) != 6471
                or len(self.val_dataloader.dataset) != 548
                or len(self.train_dataloader) != 404
                or self.train_dataloader.collate_fn.stop_epoch != 72):
            raise ValueError('Expected epoch80 continuation, original split/batches and stage2 augmentation')
        if (self.ema.updates != 32320 or self.ema.decay != .9999 or self.ema.warmups != 1000
                or list(self.lr_scheduler.milestones) != [500]):
            raise ValueError('Expected the restored native EMA and scheduler')
        self.lr_change = reduce_learning_rates(self.optimizer, self.lr_scheduler, self.lr_warmup_scheduler)
        for group in self.optimizer.param_groups:
            for parameter in group['params']:
                if group['lr'] not in (1.25e-6, 2.5e-5):
                    raise ValueError('Unexpected lowered continuation learning rate')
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

    def evaluate_components(self, epoch):
        metrics = {}
        for name, model in (('ema', self.ema.module), ('raw', dist_utils.de_parallel(self.model))):
            # Match standalone evaluation flags, then retain the exact trainable set.
            parameters = list(model.parameters())
            requires_grad = [parameter.requires_grad for parameter in parameters]
            try:
                model.requires_grad_(False)
                metrics[name], _ = evaluate(model, self.criterion, self.postprocessor,
                    self.val_dataloader, self.evaluator, self.device, epoch, use_wandb=False)
                metric_vector(metrics[name])
            finally:
                for parameter, enabled in zip(parameters, requires_grad):
                    parameter.requires_grad_(enabled)
        return metrics

    def fit(self, reference_ema, reference_raw):
        self.train()
        references = load_references(reference_ema, reference_raw)
        initial = self.evaluate_components(self.last_epoch)
        deviations = {key: [abs(a-b) for a,b in zip(metric_vector(initial[key]),
                            metric_vector(references[key]))] for key in ('ema','raw')}
        passed = all(max(values) <= METRIC_TOLERANCE for values in deviations.values())
        passed = all(dist_utils.all_gather(passed))
        if dist_utils.is_main_process():
            write_json(self.output_dir/'initial_validation.json', dict(passed=passed,
                epoch=79, components=initial, metric_deviations=deviations,
                metric_tolerance=METRIC_TOLERANCE, restored=self.resume_metadata,
                learning_rate_change=self.lr_change, world_size=8, precision='FP32',
                data_rng='Seed0 rebuilt; source checkpoint does not contain RNG state'))
            write_json(self.output_dir/'status.json', dict(status='training' if passed else 'failed',
                initial_validation_passed=passed, completed_epochs=80, continued_epochs=0,
                ema_updates=self.ema.updates, learning_rates=self.lr_change['after']))
        if dist_utils.is_dist_available_and_initialized():
            torch.distributed.barrier()
        if not passed:
            raise RuntimeError('Restored raw/EMA did not reproduce the twelve reference metrics')
        # Validation may consume RNG; the training stream starts from the documented seed.
        dist_utils.setup_seed(self.cfg.seed)
        started = time.monotonic()
        updates = skips = 0
        best_ap = float('-inf')
        best_epoch = None
        initial_updates = self.resume_metadata['optimizer_updates']
        for epoch in range(80, 120):
            if self.last_epoch != epoch-1:
                raise RuntimeError('Continuation epoch counter changed unexpectedly')
            self.train_dataloader.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)
            lr_before = [group['lr'] for group in self.optimizer.param_groups]
            train_stats = train_one_epoch(self.model, self.criterion, self.train_dataloader,
                self.optimizer, self.device, epoch, use_wandb=False, epochs=120,
                max_norm=self.cfg.clip_max_norm, print_freq=self.cfg.print_freq,
                ema=self.ema, scaler=self.scaler, lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer, output_dir=self.output_dir, log_optimizer_updates=True)
            actual, skipped = train_stats['optimizer_updates'], train_stats['optimizer_skipped_steps']
            if actual+skipped != len(self.train_dataloader):
                raise RuntimeError('Optimizer attempt accounting differs from training batches')
            updates += actual
            skips += skipped
            self.lr_scheduler.step()
            self.last_epoch = epoch
            if [group['lr'] for group in self.optimizer.param_groups] != lr_before:
                raise RuntimeError('Learning rate changed inside the fixed-LR continuation')
            metrics = self.evaluate_components(epoch)
            ap = metric_vector(metrics['ema'])[0]
            improved = ap > best_ap
            if improved:
                best_ap, best_epoch = ap, epoch
            record = dict(epoch=epoch, completed_epochs=epoch+1, continued_epochs=epoch-79,
                metrics=metrics['ema'], raw_metrics=metrics['raw'], ap=ap,
                best_ap=best_ap, best_epoch=best_epoch, actual_updates=actual,
                skipped_updates=skipped, continuation_optimizer_updates=updates,
                continuation_skipped_updates=skips, total_optimizer_updates=initial_updates+updates,
                total_skipped_updates=self.resume_metadata.get('skipped_updates', 0)+skips,
                ema_updates=self.ema.updates, learning_rates=lr_before,
                train=train_stats, elapsed_seconds=time.monotonic()-started)
            if dist_utils.is_main_process():
                state = self.state_dict()
                state.update(checkpoint_role='full80_plus40_complete_resume_state',
                    metrics=metrics['ema'], raw_metrics=metrics['raw'], epoch=epoch,
                    completed_epochs=epoch+1, continued_epochs=epoch-79,
                    continuation_optimizer_updates=updates, continuation_skipped_updates=skips)
                torch.save(state, self.output_dir/'last.pth')
                if improved:
                    torch.save(state, self.output_dir/'best.pth')
                with (self.output_dir/'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record, allow_nan=False)+'\n')
                write_json(self.output_dir/'status.json', dict(record,
                    status='completed' if epoch == 119 else 'training', initial_validation_passed=True))


def main():
    import yaml
    from src.core import YAMLConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--reference-ema', required=True)
    parser.add_argument('--reference-raw', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--variant', required=True, choices=('sampling','v256'))
    args = parser.parse_args()
    dist_utils.setup_distributed(seed=0)
    output = Path(args.output_dir)
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Continuation requires exactly eight GPU processes')
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            write_json(output/'status.json', dict(status='initializing', completed_epochs=80,
                                                continued_epochs=0))
        torch.distributed.barrier()
        cfg = YAMLConfig(args.config)
        if cfg.epochs != 120 or cfg.tuning is not None:
            raise ValueError('Expected total epochs120 and full-state resume without tuning')
        # Reuse the original architecture/optimizer validation before the runtime LR change.
        original = deepcopy(cfg.yaml_cfg)
        original.update(epochs=80, last_epoch=-1, resume=None, tuning=None)
        validate_protocol(SimpleNamespace(yaml_cfg=original, resume=None, tuning=None,
                                          last_epoch=-1, epochs=80), args.variant)
        if (cfg.yaml_cfg['train_dataloader']['collate_fn']['stop_epoch'] != 72
                or cfg.yaml_cfg['train_dataloader']['dataset']['transforms']['policy']['epoch'] != 72):
            raise ValueError('Continuation must retain stage2 augmentation without restart')
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        cfg.yaml_cfg['DFINECriterion']['log_ddf_diagnostics'] = True
        for key, value in dict(resume=str(Path(args.checkpoint).resolve()), output_dir=str(output),
                summary_dir=str(output/'summary'), device='cuda', seed=0).items():
            setattr(cfg, key, value)
            cfg.yaml_cfg[key] = value
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            cfg.model
        solver = ContinuationSolver(cfg)
        if dist_utils.is_main_process():
            (output/'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
            write_json(output/'provenance.json', dict(source=str(ROOT), variant=args.variant,
                checkpoint=cfg.resume, reference_ema=str(Path(args.reference_ema).resolve()),
                reference_raw=str(Path(args.reference_raw).resolve()), start_epoch=80, end_epoch=119,
                continuation_epochs=40, total_epochs=120, world_size=8, train_batch=16, val_batch=32,
                learning_rate_factor=.1, backbone_lr=1.25e-6, other_lr=2.5e-5,
                learning_rate_note='effective_config retains original construction LRs; restored runtime LRs are multiplied by 0.1',
                ema_decay=.9999, ema_warmups=1000, optimizer_scaler_ema_restored=True,
                warmup_restarted=False, augmentation_restarted=False, stage2_rollback=False,
                raw_and_ema_validation_every_epoch=True, validation_precision='FP32',
                criterion_inputs_fp32=True, seed=0,
                rng='Seed0 rebuilt; original checkpoint did not store RNG/loader generator state',
                best_checkpoint='Best EMA AP among the forty continuation epochs; compare separately with epoch80 baseline'))
        solver.fit(args.reference_ema, args.reference_raw)
    except BaseException as error:
        failed = True
        if dist_utils.is_main_process() and output.exists():
            path = output/'status.json'
            status = json.loads(path.read_text()) if path.exists() else {}
            status.update(status='failed', error=f'{type(error).__name__}: {error}')
            write_json(path, status)
        raise
    finally:
        if failed and dist_utils.is_dist_available_and_initialized():
            torch.distributed.destroy_process_group()
        elif not failed:
            dist_utils.cleanup()


if __name__ == '__main__':
    main()
