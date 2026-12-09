#!/usr/bin/env python3
"""Resume the full two-layer best state from internal epoch86 to120 without rollback."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.core import YAMLConfig
from src.misc import dist_utils
from src.solver.det_engine import evaluate, train_one_epoch
from tools.query_boundary_content_second import install_second_boundary_content
from tools.train_boundary_query import write_json
from tools.train_query_boundary_content_two_layer_full120 import TwoLayerContentSolver, POLICY
from tools.train_query_full80 import validate_protocol

ROLE = 'two_layer_boundary_content_internal86_to120_without_rollback'
METRIC_TOLERANCE = 1e-8
UPDATES_PER_EPOCH = 404


def optimizer_steps(state):
    entries = state.get('state', {})
    steps = [int(item['step']) for item in entries.values() if 'step' in item]
    if not steps or len(steps) != len(entries) or min(steps) != max(steps):
        raise ValueError('Optimizer update counters are inconsistent')
    return steps[0]


def resume_metadata(state, evaluated, end_epoch=120):
    required = ('model', 'ema', 'optimizer', 'scaler', 'lr_scheduler', 'lr_warmup_scheduler')
    if (end_epoch != 120 or state.get('last_epoch') != 85
            or any(not isinstance(state.get(key), dict) or not state[key] for key in required)):
        raise ValueError('Expected complete internal epoch86 state and the approved epoch120 endpoint')
    model, ema = state['model'], state['ema']
    if (len(model) != 1296 or any(sum(key.startswith(prefix) for key in model) != 12
            for prefix in ('boundary_content.head.', 'boundary_content_second.head.'))
            or not isinstance(ema.get('module'), dict) or ema['module'].keys() != model.keys()
            or ema.get('updates') != 86*UPDATES_PER_EPOCH):
        raise ValueError('Expected both complete content heads and internal epoch86 EMA counters')
    if (evaluated.get('completed_epochs') != 101 or evaluated.get('epoch') != 100
            or evaluated.get('native_last_epoch') != state['last_epoch']
            or evaluated.get('ema', {}).get('updates') != ema['updates']):
        raise ValueError('Expected source best at outer101, with internal epoch86 state')
    steps = optimizer_steps(state['optimizer'])
    if steps != 34731:
        raise ValueError('Expected the source best optimizer history, including13 skipped updates')
    warmup = state['lr_warmup_scheduler']
    if warmup.get('last_step', -1) < 500 or warmup.get('warmup_duration') != 500:
        raise ValueError('Original warmup must be finished')
    return dict(source_last_epoch=85, source_internal_completed_epochs=86,
        source_outer_completed_epochs=101, start_epoch=86, end_epoch=end_epoch,
        optimizer_updates=steps, ema_updates=ema['updates'], skipped_updates=ema['updates']-steps,
        scaler_scale=state['scaler'].get('scale'), warmup_last_step=warmup['last_step'],
        scheduler_last_epoch=state['lr_scheduler'].get('last_epoch'))


def assert_same_tensors(actual, expected, label):
    if (actual.keys() != expected.keys()
            or any(not torch.equal(value.detach().cpu(), expected[key].detach().cpu())
                   for key, value in actual.items())):
        raise ValueError(f'{label} parameters/buffers differ from the complete source state')


def verify_source_tensors(state, evaluated):
    assert_same_tensors(state['model'], evaluated['model'], 'evaluated raw')
    assert_same_tensors(state['ema']['module'], evaluated['ema']['module'], 'evaluated EMA')


def preserve_learning_rates(optimizer, scheduler, warmup):
    rates = [group['lr'] for group in optimizer.param_groups]
    if not warmup.finished() or set(rates) != {1.25e-5, 2.5e-4}:
        raise ValueError('Expected finished warmup and unchanged source learning rates')
    if list(scheduler.base_lrs) != [group['initial_lr'] for group in optimizer.param_groups]:
        raise ValueError('Scheduler and optimizer base rates disagree')
    return rates


def apply_learning_rate_factor(optimizer, scheduler, warmup, factor=1.):
    if factor not in (1., .1):
        raise ValueError('Approved continuation learning-rate factors are1.0 and0.1')
    rates = preserve_learning_rates(optimizer, scheduler, warmup)
    if factor == 1.:
        return rates
    # Scale restored LR fields only; AdamW moments/counters and scheduler progress stay intact.
    for group in optimizer.param_groups:
        group['lr'] *= factor
        group['initial_lr'] *= factor
    scheduler.base_lrs = [rate*factor for rate in scheduler.base_lrs]
    scheduler._last_lr = [rate*factor for rate in scheduler._last_lr]
    warmup.warmup_end_values = [rate*factor for rate in warmup.warmup_end_values]
    return [group['lr'] for group in optimizer.param_groups]


class TwoLayerContentContinuation(TwoLayerContentSolver):
    def load_resume_state(self, path):
        state = torch.load(path, map_location='cpu', weights_only=False)
        evaluated = torch.load(Path(path).parent/'evaluated/best.pth', map_location='cpu', weights_only=False)
        self.resume_info = resume_metadata(state, evaluated, self.cfg.epochs)
        verify_source_tensors(state, evaluated)
        self.source_reference_metrics = evaluated['metrics']['coco_eval_bbox']
        if len(self.source_reference_metrics) != 12:
            raise ValueError('Expected the source best twelve EMA metrics')
        # Preserve raw, EMA, optimizer, scaler and both schedulers independently.
        self.load_state_dict(state)
        assert_same_tensors(dist_utils.de_parallel(self.model).state_dict(), state['model'], 'restored raw')
        assert_same_tensors(self.ema.module.state_dict(), state['ema']['module'], 'restored EMA')
        if optimizer_steps(self.optimizer.state_dict()) != self.resume_info['optimizer_updates']:
            raise ValueError('Optimizer update history was not restored')
        return self.resume_info

    def evaluate_components(self, epoch):
        metrics = {}
        for name, model in (('ema', self.ema.module), ('raw', dist_utils.de_parallel(self.model))):
            parameters = list(model.parameters())
            flags = [parameter.requires_grad for parameter in parameters]
            try:
                model.requires_grad_(False)
                metrics[name], _ = evaluate(model, self.criterion, self.postprocessor,
                    self.val_dataloader, self.evaluator, self.device, epoch, use_wandb=False)
            finally:
                for parameter, flag in zip(parameters, flags):
                    parameter.requires_grad_(flag)
            values = metrics[name]['coco_eval_bbox']
            if len(values) != 12 or not all(torch.isfinite(torch.tensor(value)) for value in values):
                raise ValueError('Expected twelve finite COCO metrics')
        return metrics

    def continue_training(self, source, lr_factor=1.):
        self.train()
        info = self.resume_info
        if (self.last_epoch != info['start_epoch']-1 or len(self.train_dataloader) != UPDATES_PER_EPOCH
                or len(self.val_dataloader.dataset) != 548
                or self.train_dataloader.collate_fn.stop_epoch != 72):
            raise ValueError('Expected internal epoch86,404 updates/epoch and original late-stage augmentation')
        # Native train() has restored the full state and checked the original optimizer protocol.
        self.learning_rate_factor = lr_factor
        rates = apply_learning_rate_factor(self.optimizer, self.lr_scheduler,
                                          self.lr_warmup_scheduler, lr_factor)
        initial = self.evaluate_components(self.last_epoch)
        deviation = max(abs(actual-expected) for actual, expected in
            zip(initial['ema']['coco_eval_bbox'], self.source_reference_metrics))
        passed = all(dist_utils.all_gather(deviation <= METRIC_TOLERANCE))
        protocol = dict(POLICY, method=ROLE, epochs=120, continuation_epochs=34,
            source_internal_completed_epochs=86, source_outer_completed_epochs=101,
            resume_checkpoint=str(self.cfg.resume), source_run=str(source), resume_info=info,
            learning_rates=rates, learning_rate_factor=lr_factor, optimizer_scaler_ema_schedulers_restored=True,
            warmup_restarted=False, augmentation_restarted=False, stage2_rollback=False,
            rng='Seed0 rebuilt: source checkpoint does not contain RNG state; not an exact step replay')
        if dist_utils.is_main_process():
            write_json(self.output_dir/'initial_validation.json', dict(passed=passed,
                components=initial, max_metric_deviations=dict(ema=deviation),
                metric_tolerance=METRIC_TOLERANCE, full_state_matches_evaluated_best=True,
                references_available=['ema'], restored=info, learning_rates=rates,
                learning_rate_factor=lr_factor))
            write_json(self.output_dir/'provenance.json', protocol)
            write_json(self.output_dir/'gradient_protocol.json', protocol)
            write_json(self.output_dir/'status.json', dict(status='training' if passed else 'failed',
                completed_epochs=86, continued_epochs=0, initial_validation_passed=passed,
                source_outer_completed_epochs=101, total_optimizer_updates=info['optimizer_updates'],
                total_skipped_updates=info['skipped_updates'], ema_updates=self.ema.updates,
                learning_rates=rates, learning_rate_factor=lr_factor))
        if not passed:
            raise RuntimeError('Restored source best EMA metrics failed to reproduce')
        dist_utils.setup_seed(0)
        self.run_epochs(initial, rates)

    def run_epochs(self, initial, rates):
        info = self.resume_info
        start, end = info['start_epoch'], info['end_epoch']
        lr_factor = getattr(self, 'learning_rate_factor', 1.)
        best = {key: values['coco_eval_bbox'][0] for key, values in initial.items()}
        best_paths = {key: str(self.output_dir/f'best_{key}.pth') for key in best}
        if dist_utils.is_main_process():
            state = self.state_dict()
            state.update(checkpoint_role=ROLE, completed_epochs=start, continued_epochs=0,
                source_outer_completed_epochs=info['source_outer_completed_epochs'],
                source_internal_completed_epochs=start, metrics=initial['ema'], raw_metrics=initial['raw'],
                best_ap_including_source=best, best_checkpoints=best_paths,
                learning_rates=rates, learning_rate_factor=lr_factor)
            for key in best:
                torch.save(state, self.output_dir/f'best_{key}.pth')
            del state
        updates = skips = 0
        started = time.monotonic()
        for epoch in range(start, end):
            if self.last_epoch != epoch-1:
                raise RuntimeError('Continuation epoch changed unexpectedly')
            self.train_dataloader.set_epoch(epoch)
            self.train_dataloader.sampler.set_epoch(epoch)
            stats = train_one_epoch(self.model, self.criterion, self.train_dataloader, self.optimizer,
                self.device, epoch, use_wandb=False, epochs=end, max_norm=self.cfg.clip_max_norm,
                print_freq=self.cfg.print_freq, ema=self.ema, scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler, writer=self.writer,
                output_dir=self.output_dir, log_optimizer_updates=True)
            if stats['optimizer_updates']+stats['optimizer_skipped_steps'] != UPDATES_PER_EPOCH:
                raise RuntimeError('Unexpected epoch update budget')
            updates += stats['optimizer_updates']
            skips += stats['optimizer_skipped_steps']
            self.lr_scheduler.step()
            self.last_epoch = epoch
            if [group['lr'] for group in self.optimizer.param_groups] != rates:
                raise RuntimeError('Continuation learning rate changed')
            if self.ema.updates != info['ema_updates']+(epoch+1-start)*UPDATES_PER_EPOCH:
                raise RuntimeError('EMA update counter lost continuity')
            if optimizer_steps(self.optimizer.state_dict()) != info['optimizer_updates']+updates:
                raise RuntimeError('Optimizer update counter lost continuity')
            metrics = self.evaluate_components(epoch)
            improved = {key: metrics[key]['coco_eval_bbox'][0] > best[key] for key in best}
            for key in best:
                if improved[key]: best[key] = metrics[key]['coco_eval_bbox'][0]
            record = dict(epoch=epoch, completed_epochs=epoch+1, continued_epochs=epoch+1-start,
                source_internal_completed_epochs=start,
                source_outer_completed_epochs=info['source_outer_completed_epochs'],
                metrics=metrics['ema'], raw_metrics=metrics['raw'],
                continuation_optimizer_updates=updates, continuation_skipped_updates=skips,
                total_optimizer_updates=info['optimizer_updates']+updates,
                total_skipped_updates=info['skipped_updates']+skips, ema_updates=self.ema.updates,
                learning_rates=rates, learning_rate_factor=lr_factor,
                best_ap_including_source=best, best_checkpoints=best_paths,
                train=stats, elapsed_seconds=time.monotonic()-started)
            if dist_utils.is_main_process():
                state = self.state_dict()
                state.update(record, checkpoint_role=ROLE)
                torch.save(state, self.output_dir/'last.pth')
                for key in best:
                    if improved[key]: torch.save(state, self.output_dir/f'best_{key}.pth')
                del state
                with (self.output_dir/'metrics.jsonl').open('a') as handle:
                    handle.write(json.dumps(record, allow_nan=False)+'\n')
                write_json(self.output_dir/'status.json', dict(record,
                    status='completed' if epoch == end-1 else 'training'))
            torch.distributed.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--source-run', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--end-epoch', type=int, default=120)
    parser.add_argument('--lr-factor', type=float, choices=(1., .1), default=1.)
    args = parser.parse_args()
    if args.end_epoch != 120:
        raise ValueError('This continuation ends at internal120 epochs')
    dist_utils.setup_distributed(seed=0)
    output, source = Path(args.output_dir).resolve(), Path(args.source_run).resolve()
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Expected one full eight-GPU node')
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            write_json(output/'status.json', dict(status='restoring', completed_epochs=86,
                                                  learning_rate_factor=args.lr_factor))
        torch.distributed.barrier()
        cfg = YAMLConfig(args.config)
        if cfg.epochs != 120:
            raise ValueError('Expected the original120-epoch configuration')
        cfg.epochs = 80
        try:
            validate_protocol(cfg, 'sampling')
        finally:
            cfg.epochs = 120
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        cfg.yaml_cfg['DFINECriterion']['log_ddf_diagnostics'] = True
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            install_second_boundary_content(cfg.model)
        for key, value in dict(resume=str(source/'results/best_stg2.pth'), epochs=120,
                device='cuda', seed=0, output_dir=str(output), summary_dir=str(output/'summary')).items():
            setattr(cfg, key, value)
            cfg.yaml_cfg[key] = value
        if dist_utils.is_main_process():
            (output/'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
        TwoLayerContentContinuation(cfg).continue_training(source, lr_factor=args.lr_factor)
    except BaseException as error:
        failed = True
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=True)
            write_json(output/'failure.json', dict(error=f'{type(error).__name__}: {error}'))
        raise
    finally:
        if failed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        else:
            dist_utils.cleanup()


if __name__ == '__main__':
    main()
