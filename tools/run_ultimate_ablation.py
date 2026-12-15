#!/usr/bin/env python3
"""One explicit build/train/evaluate entry for all eight G5/C/Q combinations."""
import argparse
from contextlib import contextmanager
import itertools
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.core import YAMLConfig
from src.core import yaml_config as yaml_config_module
from src.core.yaml_utils import load_config
from src.misc import dist_utils
from src.solver.det_engine import evaluate, train_one_epoch
from tools import train_g5_wide_evidence_full120 as wide
from tools import train_query_full80 as native
from tools.final_only_sampling_gradient import FinalOnlySamplingGradient
from tools.train_boundary_query import write_json
from tools.ultimate_ablation_model import VARIANTS, component_flags, configure_ablation


def read_config(path):
    # The archive loader has a mutable default; supply a fresh dictionary so
    # sequential variant inspection does not inherit an earlier configuration.
    with patch.object(yaml_config_module, 'load_config', lambda path: load_config(path, {})):
        return YAMLConfig(str(path))


def validate_config(cfg):
    data = cfg.yaml_cfg
    variant = data.get('ablation', {}).get('variant')
    component_flags(variant)
    # All variants are assembled from the identical source detector. This
    # validates shared losses, query count, initialization and optimizer rules.
    epochs = cfg.epochs
    try:
        cfg.epochs = 80
        native.validate_protocol(cfg, 'sampling')
    finally:
        cfg.epochs = epochs
    if epochs != 120 or data['train_dataloader']['collate_fn']['stop_epoch'] != 72:
        raise ValueError('The unified protocol is 120 epochs with augmentation stopping at 72')
    return variant


def validate_initialization(state):
    if (state.get('checkpoint_role') != native.INITIALIZATION_ROLE
            or state.get('optimization_steps') != 0 or state.get('seed') != 0
            or state.get('variant') != 'sampling' or not isinstance(state.get('model'), dict)
            or any(key in state for key in ('optimizer', 'ema', 'scaler', 'lr_scheduler'))):
        raise ValueError('Use a zero-update common initialization with only the backbone pretrained')


def checkpoint_state(checkpoint, component):
    if component == 'model' and isinstance(checkpoint.get('model'), dict):
        return checkpoint['model']
    if component == 'ema' and isinstance(checkpoint.get('ema'), dict):
        state = checkpoint['ema'].get('module')
        if isinstance(state, dict):
            return state
    raise ValueError('Select an existing checkpoint component explicitly: model or ema')


def build_model(config, initialization=None, checkpoint=None, component=None):
    if initialization is not None and checkpoint is not None:
        raise ValueError('Common initialization and trained checkpoint are separate loading modes')
    cfg = read_config(config)
    variant = validate_config(cfg)
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        source = cfg.model
    provenance = dict(variant=variant, components=component_flags(variant),
        initialization_mode='random_inspection_only', seed=0, source_state_tensors=len(source.state_dict()))
    if initialization is not None:
        initial = torch.load(initialization, map_location='cpu', weights_only=False)
        validate_initialization(initial)
        source.load_state_dict(initial['model'], strict=True)
        provenance.update(initialization=str(Path(initialization).resolve()),
            initialization_mode='backbone_only_zero_update', optimization_steps=0,
            strict_initialization_load=True)
        del initial
    model = configure_ablation(source, variant)
    if component_flags(variant)['g5']:
        provenance['frozen_unused_encoder_parameters'] = wide.freeze_unused_encoders(model)
    if checkpoint is not None:
        trained = torch.load(checkpoint, map_location='cpu', weights_only=False)
        saved_variant = trained.get('ablation_variant')
        if saved_variant is not None and saved_variant != variant:
            raise ValueError(f'Checkpoint variant {saved_variant} does not match {variant}')
        model.load_state_dict(checkpoint_state(trained, component), strict=True)
        provenance.update(initialization_mode='trained_checkpoint',
            checkpoint=str(Path(checkpoint).resolve()), component=component, strict_load=True)
        del trained
    cfg._model = model
    provenance.update(state_tensors=len(model.state_dict()),
        parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    return cfg, model, provenance


@contextmanager
def model_execution(model, variant, checkpoint_encoding=False):
    """Required for every new-G5 forward, including checkpoint recomputation."""
    if component_flags(variant)['g5']:
        with wide.wide_training_context(model, checkpoint_encoding=checkpoint_encoding) as context:
            yield context
    else:
        yield None


def protocol(variant):
    return dict(variant=variant, components=component_flags(variant), epochs=120,
        seed=0, train_batch=16, val_batch=32, decoder_layers=6, ordinary_queries=300,
        ddf=False, augmentation_stop_epoch=72, lr_decay_start=72, lr_decay_end=120,
        lr_min_factor=.1, stage2_rollback=False, ema_clock='attempt',
        q_sampler_gradient='final_bbox_giou' if component_flags(variant)['q'] else None,
        g5_evidence=dict(wide.WIDE_SETTINGS) if component_flags(variant)['g5'] else None)


class UltimateSolver(native.Full80Solver):
    def train(self):
        super().train()
        self.variant = self.cfg.yaml_cfg['ablation']['variant']
        self.flags = component_flags(self.variant)
        self.successful_updates = 0
        self.sampling_route = self.route_hook = None
        if self.flags['q']:
            self.sampling_route = FinalOnlySamplingGradient(
                dist_utils.de_parallel(self.model).first_sampling_head.projection.weight)
            self.sampling_route.__enter__()
            self.route_hook = self.criterion.register_forward_hook(self.prepare_sampling_gradient)
        self.optimizer.register_step_post_hook(self.record_step)
        self.lr_scheduler = wide.install_late_cosine_scheduler(
            self.optimizer, self.lr_warmup_scheduler, self.cfg)
        if (self.last_epoch != -1 or self.optimizer.state or self.ema.updates != 0
                or len(self.train_dataloader) != 404):
            raise RuntimeError('Expected fresh training, fresh EMA and 404 batches per epoch')

    def prepare_sampling_gradient(self, _module, _inputs, losses):
        if torch.is_grad_enabled():
            self.sampling_route.prepare(losses, self.scaler.get_scale())

    def record_step(self, *_args):
        self.successful_updates += 1
        # Native train_one_epoch clears gradients immediately after the step.
        if getattr(self, 'preflight_gradient_probe', False):
            raw = dist_utils.de_parallel(self.model)
            prefixes = ['backbone.', 'encoder.', 'decoder.']
            if self.flags['c']:
                prefixes += ['frontend.delta_projection.']
            if self.flags['q']:
                prefixes += ['first_sampling_head.', 'boundary_content.head.content_out.']
            if self.flags['g5']:
                prefixes += ['refiner.heads.0.']
            norms = {}
            for prefix in prefixes:
                gradients = [p.grad.detach().float().square().sum() for name, p in raw.named_parameters()
                             if name.startswith(prefix) and p.grad is not None]
                norms[prefix] = float(torch.stack(gradients).sum().sqrt()) if gradients else 0.
            self.preflight_gradient_norms = norms

    def close_routes(self):
        if self.route_hook is not None:
            self.route_hook.remove()
        if self.sampling_route is not None:
            self.sampling_route.__exit__(None, None, None)

    def train_batches(self, loader, epoch):
        raw = dist_utils.de_parallel(self.model)
        with model_execution(raw, self.variant, checkpoint_encoding=True) as context:
            stats = train_one_epoch(self.model, self.criterion, loader, self.optimizer,
                self.device, epoch, epochs=self.cfg.epochs, use_wandb=False,
                max_norm=self.cfg.clip_max_norm, print_freq=self.cfg.print_freq,
                ema=self.ema, scaler=self.scaler, lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer, output_dir=self.output_dir, log_optimizer_updates=True)
            counts = wide.validate_cache_counts(context.report()) if context else None
        return stats, counts

    def evaluate_components(self, epoch):
        results = {}
        for name, model in (('raw', dist_utils.de_parallel(self.model)), ('ema', self.ema.module)):
            with wide.evaluation_parameters(model), model_execution(model, self.variant) as context:
                results[name], _ = evaluate(model, self.criterion, self.postprocessor,
                    self.val_dataloader, self.evaluator, self.device, epoch, use_wandb=False)
                if context:
                    wide.validate_cache_counts(context.report())
            values = results[name]['coco_eval_bbox']
            if len(values) != 12 or not all(math.isfinite(value) for value in values):
                raise RuntimeError('Expected twelve finite metrics for raw and EMA')
        return results

    def save_checkpoints(self, record, improved):
        rank_rng = dist_utils.all_gather(wide.capture_rank_rng(self))
        if dist_utils.is_main_process():
            state = self.state_dict()
            state.update(record, ablation_variant=self.variant,
                training_protocol=protocol(self.variant), initialization=self.provenance, rank_rng=rank_rng)
            for filename in [f'epoch_{self.last_epoch+1:03d}.pth', 'last.pth',
                             *[f'best_{name}.pth' for name, better in improved.items() if better]]:
                torch.save(state, self.output_dir / filename)

    def run_epochs(self):
        best = dict(raw=float('-inf'), ema=float('-inf'))
        updates = skips = attempted = 0
        start = time.monotonic()
        for epoch in range(self.cfg.epochs):
            if self.last_epoch != epoch - 1:
                raise RuntimeError('Training epoch lost continuity')
            self.train_dataloader.set_epoch(epoch)
            self.train_dataloader.sampler.set_epoch(epoch)
            start_lrs = [group['lr'] for group in self.optimizer.param_groups]
            stats, counts = self.train_batches(self.train_dataloader, epoch)
            actual, skipped = int(stats['optimizer_updates']), int(stats['optimizer_skipped_steps'])
            if actual + skipped != len(self.train_dataloader):
                raise RuntimeError('Unexpected epoch update count')
            updates += actual
            skips += skipped
            attempted += len(self.train_dataloader)
            wide.advance_epoch_scheduler(self.lr_scheduler, self.lr_warmup_scheduler)
            self.last_epoch = epoch
            if (self.lr_scheduler.last_epoch != epoch+1 or self.ema.updates != attempted
                    or self.successful_updates != updates):
                raise RuntimeError('Optimizer, EMA or scheduler counters lost continuity')
            metrics = self.evaluate_components(epoch)
            improved = {name: metrics[name]['coco_eval_bbox'][0] > best[name] for name in best}
            for name in best:
                best[name] = max(best[name], metrics[name]['coco_eval_bbox'][0])
            record = dict(epoch=epoch, completed_epochs=epoch+1, ablation_variant=self.variant,
                metrics=metrics['ema'], raw_metrics=metrics['raw'], best_ap=dict(best),
                optimizer_updates=updates, skipped_updates=skips, attempted_updates=attempted,
                ema_updates=self.ema.updates, stage2_rollback=False, train=stats, g5_counts=counts,
                training_start_learning_rates=start_lrs,
                learning_rates=[group['lr'] for group in self.optimizer.param_groups],
                elapsed_seconds=time.monotonic()-start)
            self.save_checkpoints(record, improved)
            if dist_utils.is_main_process():
                with (self.output_dir/'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record, allow_nan=False)+'\n')
                write_json(self.output_dir/'status.json', dict(record,
                    status='completed' if epoch == self.cfg.epochs-1 else 'training'))
            torch.distributed.barrier()


class FirstBatches:
    def __init__(self, loader, count=3):
        self.loader, self.count = loader, count

    def __len__(self):
        return self.count

    def __iter__(self):
        return itertools.islice(self.loader, self.count)


def preflight(solver):
    solver.train_dataloader.set_epoch(0)
    solver.train_dataloader.sampler.set_epoch(0)
    solver.preflight_gradient_probe = True
    stats, counts = solver.train_batches(FirstBatches(solver.train_dataloader), 0)
    norms = getattr(solver, 'preflight_gradient_norms', {})
    if (stats['optimizer_updates'] != 3 or stats['optimizer_skipped_steps'] != 0
            or not norms or not all(math.isfinite(n) and n > 0 for n in norms.values())
            or (solver.flags['q'] and solver.sampling_route.replacements != 3)):
        raise RuntimeError(f'Three-step preflight failed: {stats}, gradients={norms}')
    ranks = dist_utils.all_gather(dict(rank=dist_utils.get_rank(), passed=True,
        gradient_norms=norms, stats=stats, g5_counts=counts))
    if dist_utils.is_main_process():
        write_json(solver.output_dir/'preflight.json', dict(passed=True,
            protocol=protocol(solver.variant), initialization=solver.provenance, ranks=ranks,
            updates_discarded=True, world_size=dist_utils.get_world_size()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config', type=Path, required=True)
    parser.add_argument('--phase', choices=('inspect', 'preflight', 'train', 'evaluate'), required=True)
    parser.add_argument('--initialization', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--component', choices=('model', 'ema'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--preflight-report', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.phase in ('preflight', 'train') and (args.initialization is None or args.checkpoint is not None):
        parser.error('Fresh preflight/train requires --initialization and forbids --checkpoint')
    if args.phase == 'evaluate' and (args.checkpoint is None or args.component is None):
        parser.error('Evaluation requires --checkpoint and explicit --component model|ema')
    cfg, model, provenance = build_model(args.config, args.initialization, args.checkpoint, args.component)
    variant = provenance['variant']
    if args.phase == 'inspect':
        print(json.dumps(dict(provenance, protocol=protocol(variant)), indent=2))
        return
    failed = True
    solver = None
    try:
        dist_utils.setup_distributed(seed=0)
        if args.phase in ('preflight', 'train') and (dist_utils.get_world_size() != 8 or args.device != 'cuda'):
            raise ValueError('Train/preflight uses one complete eight-GPU node')
        output = (args.output_dir or Path(cfg.output_dir)).resolve()
        if args.phase == 'train':
            if args.preflight_report is None:
                parser.error('Train requires the matching --preflight-report from a separate preflight run')
            report = json.loads(args.preflight_report.read_text())
            if (not report.get('passed') or report.get('protocol') != protocol(variant)
                    or report.get('world_size') != 8 or len(report.get('ranks', [])) != 8
                    or not all(rank.get('passed') for rank in report['ranks'])
                    or report['initialization'].get('initialization') != provenance['initialization']):
                raise ValueError('Preflight does not match this variant and initialization')
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            write_json(output/'configuration.json', cfg.yaml_cfg)
            write_json(output/'provenance.json', provenance)
        if dist_utils.is_dist_available_and_initialized():
            torch.distributed.barrier()
        cfg.output_dir, cfg.summary_dir, cfg.device = str(output), str(output/'summary'), args.device
        if args.phase == 'evaluate':
            model.to(args.device).eval()
            loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
            with wide.evaluation_parameters(model), model_execution(model, variant) as context:
                metrics, _ = evaluate(model, cfg.criterion.to(args.device), cfg.postprocessor.to(args.device),
                    loader, cfg.evaluator, torch.device(args.device), 0, use_wandb=False)
                counts = wide.validate_cache_counts(context.report()) if context else None
            if dist_utils.is_main_process():
                write_json(output/'evaluation.json', dict(metrics=metrics, provenance=provenance,
                    component=args.component, g5_counts=counts, images=len(loader.dataset)))
        else:
            solver = UltimateSolver(cfg)
            solver.provenance = provenance
            solver.train()
            preflight(solver) if args.phase == 'preflight' else solver.run_epochs()
        failed = False
    finally:
        if solver is not None and hasattr(solver, 'sampling_route'):
            solver.close_routes()
        if failed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        else:
            dist_utils.cleanup()


if __name__ == '__main__':
    main()
