#!/usr/bin/env python3
"""Continue the exact epoch80 boundary-content detector to epoch120 without rollback."""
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
from tools.train_query_boundary_content_full80 import BoundaryContentSolver, POLICY
from tools.train_query_full80 import validate_protocol

ROLE = 'boundary_content_epoch80_continuation'
METRIC_TOLERANCE = 1e-8


def resume_metadata(state, end_epoch=120):
    required = ('model', 'ema', 'optimizer', 'scaler', 'lr_scheduler', 'lr_warmup_scheduler')
    if (end_epoch != 120 or state.get('last_epoch') != 79
            or any(not isinstance(state.get(key), dict) or not state[key] for key in required)):
        raise ValueError('Expected complete epoch80 state and the approved epoch120 endpoint')
    model, ema = state['model'], state['ema']
    if (len(model) != 1284 or sum(key.startswith('boundary_content.head.') for key in model) != 12
            or not isinstance(ema.get('module'), dict) or ema['module'].keys() != model.keys()
            or ema.get('updates') != 80*404):
        raise ValueError('Expected all original/new-head tensors and epoch80 EMA counters')
    states = state['optimizer'].get('state', {})
    steps = [int(item['step']) for item in states.values() if 'step' in item]
    if (not steps or len(steps) != len(states) or min(steps) != max(steps)
            or not 0 < steps[0] <= ema['updates']):
        raise ValueError('Optimizer update counters are inconsistent')
    warmup = state['lr_warmup_scheduler']
    if warmup.get('last_step', -1) < 500 or warmup.get('warmup_duration') != 500:
        raise ValueError('Original warmup must be finished')
    return dict(source_epoch=79, source_completed_epochs=80, start_epoch=80, end_epoch=end_epoch,
        optimizer_updates=steps[0], ema_updates=ema['updates'], skipped_updates=ema['updates']-steps[0],
        scaler_scale=state['scaler'].get('scale'), warmup_last_step=warmup['last_step'],
        scheduler_last_epoch=state['lr_scheduler'].get('last_epoch'))


def preserve_learning_rates(optimizer, scheduler, warmup):
    rates = [group['lr'] for group in optimizer.param_groups]
    if not warmup.finished() or set(rates) != {1.25e-5, 2.5e-4}:
        raise ValueError('Expected finished warmup and unchanged epoch80 learning rates')
    if list(scheduler.base_lrs) != [group['initial_lr'] for group in optimizer.param_groups]:
        raise ValueError('Scheduler and optimizer base rates disagree')
    return rates


def reference_metrics(report, component):
    values = report.get('on_metrics')
    if (report.get('passed') is not True or report.get('component') != component
            or report.get('completed_epochs') != 80 or not isinstance(values, list)
            or len(values) != 12):
        raise ValueError('Expected the successful epoch80 content-ON reference')
    return values


class BoundaryContentContinuation(BoundaryContentSolver):
    def load_resume_state(self, path):
        state = torch.load(path, map_location='cpu', weights_only=False)
        self.resume_info = resume_metadata(state, self.cfg.epochs)
        self.load_state_dict(state)
        for label, module, expected in (
                ('raw', dist_utils.de_parallel(self.model), state['model']),
                ('ema', self.ema.module, state['ema']['module'])):
            actual = module.state_dict()
            if (actual.keys() != expected.keys()
                    or any(not torch.equal(value.detach().cpu(), expected[key])
                           for key, value in actual.items())):
                raise ValueError(f'{label} parameters/buffers were not restored exactly')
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
            if len(metrics[name]['coco_eval_bbox']) != 12:
                raise ValueError('Expected all twelve COCO metrics')
        return metrics

    def continue_training(self, source):
        self.train()
        info = self.resume_info
        if (self.last_epoch != 79 or len(self.train_dataloader) != 404
                or self.train_dataloader.collate_fn.stop_epoch != 72):
            raise ValueError('Expected epoch80, original404 updates/epoch and late-stage augmentation')
        rates = preserve_learning_rates(self.optimizer, self.lr_scheduler, self.lr_warmup_scheduler)
        source_status = json.loads((source/'results/status.json').read_text())
        if (source_status['status'] != 'completed' or source_status['completed_epochs'] != 80
                or source_status['optimizer_updates'] != info['optimizer_updates']
                or source_status['ema_updates'] != info['ema_updates']):
            raise ValueError('Resume checkpoint does not match the completed source training counters')
        endpoint = torch.load(source/'results/evaluated/last.pth', map_location='cpu', weights_only=False)
        if endpoint.get('completed_epochs') != 80:
            raise ValueError('Expected the evaluated epoch80 endpoint')
        for actual, expected in ((dist_utils.de_parallel(self.model).state_dict(), endpoint['model']),
                                  (self.ema.module.state_dict(), endpoint['ema']['module'])):
            if actual.keys() != expected.keys() or any(not torch.equal(value.detach().cpu(), expected[key])
                                                      for key, value in actual.items()):
                raise ValueError('Full resume checkpoint differs from the evaluated epoch80 endpoint')
        references = {'ema': endpoint['metrics']['coco_eval_bbox']}
        del endpoint
        for component, key in (('ema', 'ema'), ('model', 'raw')):
            path = source/f'final_content_ablation_{component}.json'
            if path.exists():
                references[key] = reference_metrics(json.loads(path.read_text()), component)
        initial = self.evaluate_components(79)
        deviations = {key: max(abs(a-b) for a, b in zip(initial[key]['coco_eval_bbox'], expected))
                      for key, expected in references.items()}
        passed = all(value <= METRIC_TOLERANCE for value in deviations.values())
        passed = all(dist_utils.all_gather(passed))
        initial_head_norm = float(sum(layer.weight.detach().float().square().sum()
            for layer in dist_utils.de_parallel(self.model).boundary_content.head.content_out).sqrt())
        protocol = dict(POLICY, method=ROLE, epochs=120, source_completed_epochs=80,
            continuation_epochs=40, resume_checkpoint=str(self.cfg.resume),
            source_run=str(source), resume_info=info, learning_rates=rates,
            learning_rate_factor=1., optimizer_scaler_ema_schedulers_restored=True,
            warmup_restarted=False, augmentation_restarted=False, stage2_rollback=False,
            rng='Seed0 rebuilt: source checkpoint does not contain RNG state',
            initial_content_output_weight_norm=initial_head_norm)
        if dist_utils.is_main_process():
            write_json(self.output_dir/'initial_validation.json', dict(passed=passed,
                components=initial, max_metric_deviations=deviations, metric_tolerance=METRIC_TOLERANCE,
                full_state_matches_evaluated_endpoint=True, references_available=sorted(references),
                restored=info, learning_rates=rates))
            write_json(self.output_dir/'provenance.json', protocol)
            write_json(self.output_dir/'gradient_protocol.json', protocol)
            write_json(self.output_dir/'status.json', dict(status='training' if passed else 'failed',
                completed_epochs=80, continued_epochs=0, initial_validation_passed=passed,
                total_optimizer_updates=info['optimizer_updates'], total_skipped_updates=info['skipped_updates'],
                ema_updates=self.ema.updates, learning_rates=rates))
        if not passed:
            raise RuntimeError('Restored source metrics failed to reproduce')
        dist_utils.setup_seed(0)
        best = {key: values['coco_eval_bbox'][0] for key, values in initial.items()}
        best_paths = {key: str(self.cfg.resume) for key in best}
        updates = skips = 0
        started = time.monotonic()
        for epoch in range(80, 120):
            if self.last_epoch != epoch-1:
                raise RuntimeError('Continuation epoch changed unexpectedly')
            self.train_dataloader.set_epoch(epoch)
            self.train_dataloader.sampler.set_epoch(epoch)
            stats = train_one_epoch(self.model, self.criterion, self.train_dataloader, self.optimizer,
                self.device, epoch, use_wandb=False, epochs=120, max_norm=self.cfg.clip_max_norm,
                print_freq=self.cfg.print_freq, ema=self.ema, scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler, writer=self.writer,
                output_dir=self.output_dir, log_optimizer_updates=True)
            if stats['optimizer_updates']+stats['optimizer_skipped_steps'] != 404:
                raise RuntimeError('Unexpected epoch update budget')
            updates += stats['optimizer_updates']
            skips += stats['optimizer_skipped_steps']
            self.lr_scheduler.step()
            self.last_epoch = epoch
            if [group['lr'] for group in self.optimizer.param_groups] != rates:
                raise RuntimeError('Continuation learning rate changed')
            if self.ema.updates != info['ema_updates']+(epoch+1-80)*404:
                raise RuntimeError('EMA update counter lost continuity')
            metrics = self.evaluate_components(epoch)
            improved = {key: metrics[key]['coco_eval_bbox'][0] > best[key] for key in best}
            for key in best:
                if improved[key]:
                    best[key] = metrics[key]['coco_eval_bbox'][0]
                    best_paths[key] = str(self.output_dir/f'best_{key}.pth')
            record = dict(epoch=epoch, completed_epochs=epoch+1, continued_epochs=epoch+1-80,
                source_completed_epochs=80, metrics=metrics['ema'], raw_metrics=metrics['raw'],
                continuation_optimizer_updates=updates, continuation_skipped_updates=skips,
                total_optimizer_updates=info['optimizer_updates']+updates,
                total_skipped_updates=info['skipped_updates']+skips, ema_updates=self.ema.updates,
                learning_rates=rates, best_ap_including_source=best, best_checkpoints=best_paths,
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
                    status='completed' if epoch == 119 else 'training'))
            torch.distributed.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--source-run', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--end-epoch', type=int, default=120)
    args = parser.parse_args()
    if args.end_epoch != 120:
        raise ValueError('This continuation is the approved extension to120 epochs')
    dist_utils.setup_distributed(seed=0)
    output, source = Path(args.output_dir).resolve(), Path(args.source_run).resolve()
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Expected one full eight-GPU node')
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            write_json(output/'status.json', dict(status='restoring', completed_epochs=80))
        torch.distributed.barrier()
        cfg = YAMLConfig(args.config)
        validate_protocol(cfg, 'sampling')
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        cfg.yaml_cfg['DFINECriterion']['log_ddf_diagnostics'] = True
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            install_boundary_content(cfg.model)
        for key, value in dict(resume=str(source/'results/best_stg2.pth'), epochs=120,
                device='cuda', seed=0, output_dir=str(output), summary_dir=str(output/'summary')).items():
            setattr(cfg, key, value)
            cfg.yaml_cfg[key] = value
        if dist_utils.is_main_process():
            (output/'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
        BoundaryContentContinuation(cfg).continue_training(source)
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
