#!/usr/bin/env python3
"""Finetune the single-layer best EMA with fresh training state for32 late-stage epochs."""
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
from tools.query_boundary_content_live import install_boundary_content
from tools.train_boundary_query import write_json
from tools.train_query_boundary_content_full80 import BoundaryContentSolver, POLICY, cleanup
from tools.train_query_full80 import validate_protocol

ROLE = 'single_layer_best_ema_finetune_fresh_optimizer32'
METRIC_TOLERANCE = 1e-8
SOURCE_COMPLETED_EPOCHS = 88


def source_ema_initialization(checkpoint):
    weights = checkpoint.get('ema', {}).get('module')
    metrics = checkpoint.get('metrics', {}).get('coco_eval_bbox')
    if (checkpoint.get('completed_epochs') != SOURCE_COMPLETED_EPOCHS
            or checkpoint.get('epoch') != SOURCE_COMPLETED_EPOCHS-1
            or not isinstance(weights, dict) or len(weights) != 1284
            or sum(key.startswith('boundary_content.head.') for key in weights) != 12
            or any(key.startswith('boundary_content_second.') for key in weights)
            or not isinstance(metrics, list) or len(metrics) != 12
            or not all(torch.isfinite(torch.tensor(value)) for value in metrics)):
        raise ValueError('Expected the single-layer epoch88 best EMA and all12 reference metrics')
    return weights, dict(initialization_component='ema', source_completed_epochs=88,
        source_epoch=87, state_tensors=len(weights), reference_metrics=metrics,
        source_optimizer_loaded=False, source_ema_counter_loaded=False, full_state_resume=False)


def build_ema_finetune_model(config, source_checkpoint):
    cfg = YAMLConfig(str(config))
    validate_protocol(cfg, 'sampling')
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    cfg.yaml_cfg['DFINECriterion']['log_ddf_diagnostics'] = True
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = cfg.model
        install_boundary_content(model)
    checkpoint = torch.load(source_checkpoint, map_location='cpu', weights_only=False)
    weights, info = source_ema_initialization(checkpoint)
    model.load_state_dict(weights, strict=True)
    if any(not torch.equal(value, weights[key]) for key, value in model.state_dict().items()):
        raise ValueError('Model did not load source EMA tensors exactly')
    info.update(source_checkpoint=str(Path(source_checkpoint).resolve()), strict_load=True)
    return cfg, model, info


def validate_fresh_training_state(solver):
    if (solver.optimizer.state or solver.ema.updates != 0 or solver.last_epoch != -1
            or solver.scaler.get_scale() != 256. or solver.lr_scheduler.last_epoch != 0
            or solver.lr_warmup_scheduler.last_step != 0
            or solver.lr_warmup_scheduler.warmup_duration != 500):
        raise ValueError('Expected new optimizer, EMA counter, scaler and schedulers, with no resume')
    raw, ema = dist_utils.de_parallel(solver.model).state_dict(), solver.ema.module.state_dict()
    if raw.keys() != ema.keys() or any(not torch.equal(value, ema[key]) for key, value in raw.items()):
        raise ValueError('Fresh raw and EMA must start from identical source EMA tensors')


def configure_fresh_learning_rates(optimizer, scheduler, warmup):
    if (optimizer.state or warmup.last_step != 0 or warmup.warmup_duration != 500
            or set(group['initial_lr'] for group in optimizer.param_groups) != {1.25e-5, 2.5e-4}):
        raise ValueError('Expected original fresh optimizer rates and unstarted500-step warmup')
    # Native train validates original rates first; scale both current warmup LR and its targets.
    for group in optimizer.param_groups:
        group['lr'] *= .1
        group['initial_lr'] *= .1
    scheduler.base_lrs = [rate*.1 for rate in scheduler.base_lrs]
    scheduler._last_lr = [rate*.1 for rate in scheduler._last_lr]
    warmup.warmup_end_values = [rate*.1 for rate in warmup.warmup_end_values]
    return [group['initial_lr'] for group in optimizer.param_groups]


class EmaFinetuneSolver(BoundaryContentSolver):
    def evaluate_components(self, data_epoch):
        results = {}
        for name, model in (('raw', dist_utils.de_parallel(self.model)), ('ema', self.ema.module)):
            parameters = list(model.parameters())
            flags = [parameter.requires_grad for parameter in parameters]
            try:
                model.requires_grad_(False)
                results[name], _ = evaluate(model, self.criterion, self.postprocessor,
                    self.val_dataloader, self.evaluator, self.device, data_epoch, use_wandb=False)
            finally:
                for parameter, flag in zip(parameters, flags): parameter.requires_grad_(flag)
            values = results[name]['coco_eval_bbox']
            if len(values) != 12 or not all(torch.isfinite(torch.tensor(value)) for value in values):
                raise ValueError('Expected twelve finite COCO metrics for raw and EMA')
        return results

    def start_finetuning(self, source_info):
        self.source_info = source_info
        self.train()
        validate_fresh_training_state(self)
        if (len(self.train_dataloader) != 404 or len(self.val_dataloader.dataset) != 548
                or self.train_dataloader.collate_fn.stop_epoch != 72
                or self.train_dataloader.collate_fn.base_size != 640):
            raise ValueError('Expected original404 batches,548 validation images and late-stage640 augmentation')
        rates = configure_fresh_learning_rates(self.optimizer, self.lr_scheduler, self.lr_warmup_scheduler)
        initial = self.evaluate_components(SOURCE_COMPLETED_EPOCHS-1)
        deviations = {key: max(abs(actual-expected) for actual, expected in
            zip(values['coco_eval_bbox'], source_info['reference_metrics'])) for key, values in initial.items()}
        passed = all(dist_utils.all_gather(all(value <= METRIC_TOLERANCE for value in deviations.values())))
        protocol = dict(POLICY, method=ROLE, epochs=32, initialization=source_info,
            initialization_component='ema', source_completed_epochs=88,
            data_epochs=[88, 119], local_epochs=[0, 31], target_learning_rates=rates,
            learning_rate_factor=.1, fresh_optimizer=True, fresh_scaler=True, fresh_ema_counter=True,
            warmup_steps=500, ema_decay=.9999, ema_warmups=1000,
            stage2_rollback=False, full_state_resume=False, training_resolution=640,
            augmentation='original late-stage policy; data epoch88 onward', seed=0)
        if dist_utils.is_main_process():
            write_json(self.output_dir/'initial_validation.json', dict(passed=passed,
                components=initial, max_metric_deviations=deviations, metric_tolerance=METRIC_TOLERANCE,
                strict_ema_weight_initialization=True, raw_ema_initial_tensors_equal=True,
                optimizer_state_empty=True, ema_updates=0, scaler_scale=256.,
                initialization=source_info, target_learning_rates=rates))
            write_json(self.output_dir/'provenance.json', protocol)
            write_json(self.output_dir/'gradient_protocol.json', protocol)
            write_json(self.output_dir/'status.json', dict(status='training' if passed else 'failed',
                initial_validation_passed=passed, completed_epochs=0, finetune_completed_epochs=0,
                data_completed_epochs=88, optimizer_updates=0, skipped_updates=0, attempted_updates=0,
                ema_updates=0, initialization_component='ema', fresh_optimizer=True))
        if not passed:
            raise RuntimeError('Fresh raw and EMA failed to reproduce the source best12 metrics')
        dist_utils.setup_seed(0)
        self.run_epochs(initial, rates)

    def run_epochs(self, initial, rates):
        best = {key: values['coco_eval_bbox'][0] for key, values in initial.items()}
        best_paths = {key: str(self.output_dir/f'best_{key}.pth') for key in best}
        base = dict(checkpoint_role=ROLE, initialization_component='ema', fresh_optimizer=True,
            source_completed_epochs=88, target_learning_rates=rates, full_state_resume=False)
        if dist_utils.is_main_process():
            state = self.state_dict()
            state.update(base, local_epoch=-1, data_epoch=87, completed_epochs=0,
                finetune_completed_epochs=0, data_completed_epochs=88,
                optimizer_updates=0, skipped_updates=0, attempted_updates=0, ema_updates=0,
                metrics=initial['ema'], raw_metrics=initial['raw'],
                best_ap_including_source=best, best_checkpoints=best_paths)
            for key in best: torch.save(state, self.output_dir/f'best_{key}.pth')
            del state
        updates = skips = attempted = 0
        started = time.monotonic()
        for local_epoch in range(self.cfg.epochs):
            if self.last_epoch != local_epoch-1:
                raise RuntimeError('Local finetuning epoch lost continuity')
            data_epoch = SOURCE_COMPLETED_EPOCHS+local_epoch
            self.train_dataloader.set_epoch(data_epoch)
            self.train_dataloader.sampler.set_epoch(data_epoch)
            stats = train_one_epoch(self.model, self.criterion, self.train_dataloader, self.optimizer,
                self.device, data_epoch, epochs=SOURCE_COMPLETED_EPOCHS+self.cfg.epochs,
                use_wandb=False, max_norm=self.cfg.clip_max_norm, print_freq=self.cfg.print_freq,
                ema=self.ema, scaler=self.scaler, lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer, output_dir=self.output_dir, log_optimizer_updates=True)
            if stats['optimizer_updates']+stats['optimizer_skipped_steps'] != len(self.train_dataloader):
                raise RuntimeError('Unexpected finetuning epoch update budget')
            updates += stats['optimizer_updates']
            skips += stats['optimizer_skipped_steps']
            attempted += len(self.train_dataloader)
            if self.lr_warmup_scheduler.finished(): self.lr_scheduler.step()
            self.last_epoch = local_epoch
            current_rates = [group['lr'] for group in self.optimizer.param_groups]
            if (any(current > target for current, target in zip(current_rates, rates))
                    or (self.lr_warmup_scheduler.finished() and current_rates != rates)):
                raise RuntimeError('Finetuning learning rate exceeded or left its low target')
            if self.ema.updates != attempted or self.successful_updates != updates:
                raise RuntimeError('Fresh EMA/optimizer counters lost continuity')
            steps = [int(state['step']) for state in self.optimizer.state.values() if 'step' in state]
            if not steps or any(step != updates for step in steps):
                raise RuntimeError('Fresh AdamW step history lost continuity')
            metrics = self.evaluate_components(data_epoch)
            improved = {key: metrics[key]['coco_eval_bbox'][0] > best[key] for key in best}
            for key in best:
                if improved[key]: best[key] = metrics[key]['coco_eval_bbox'][0]
            record = dict(base, epoch=local_epoch, local_epoch=local_epoch, data_epoch=data_epoch,
                completed_epochs=local_epoch+1, finetune_completed_epochs=local_epoch+1,
                data_completed_epochs=data_epoch+1, metrics=metrics['ema'], raw_metrics=metrics['raw'],
                optimizer_updates=updates, skipped_updates=skips, attempted_updates=attempted,
                ema_updates=self.ema.updates, learning_rates=current_rates,
                best_ap_including_source=best, best_checkpoints=best_paths,
                train=stats, elapsed_seconds=time.monotonic()-started)
            if dist_utils.is_main_process():
                state = self.state_dict()
                state.update(record)
                torch.save(state, self.output_dir/'last.pth')
                for key in best:
                    if improved[key]: torch.save(state, self.output_dir/f'best_{key}.pth')
                del state
                with (self.output_dir/'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record, allow_nan=False)+'\n')
                write_json(self.output_dir/'status.json', dict(record,
                    status='completed' if local_epoch == self.cfg.epochs-1 else 'training'))
            torch.distributed.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--source-checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--finetune-epochs', type=int, default=32)
    args = parser.parse_args()
    if args.finetune_epochs != 32:
        raise ValueError('Expected32 new finetuning epochs with data epochs88..119')
    dist_utils.setup_distributed(seed=0)
    output = Path(args.output_dir).resolve()
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Expected one complete eight-GPU node')
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            write_json(output/'status.json', dict(status='initializing_from_ema', completed_epochs=0))
        torch.distributed.barrier()
        cfg, _model, info = build_ema_finetune_model(args.config, args.source_checkpoint)
        for key, value in dict(epochs=32, resume=None, tuning=None, last_epoch=-1,
                device='cuda', seed=0, output_dir=str(output), summary_dir=str(output/'summary')).items():
            setattr(cfg, key, value)
            cfg.yaml_cfg[key] = value
        if dist_utils.is_main_process():
            (output/'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
        EmaFinetuneSolver(cfg).start_finetuning(info)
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
