#!/usr/bin/env python3
"""Fresh 120-epoch pooled-content training with a continuous, non-rollback loop."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from src.solver.det_engine import evaluate, train_one_epoch
from tools import train_query_boundary_content_full80 as single
from tools import train_query_full80 as native
from tools.query_boundary_point_content import (
    BoundaryPointContentReconstruction, install_boundary_point_content)
from tools.train_boundary_query import write_json

NATIVE_VALIDATE = native.validate_protocol
POLICY = dict(single.POLICY, method='fresh_boundary_pooled_content_full120', epochs=120,
    content_head_seed=0, pooled_head_seed=1, pooled_head_parameters=45312,
    total_content_parameters=121248, aggregation_order='pooled', stage2_rollback=False,
    native_fit_used=False, new_content_supervision='all_original_weighted_losses',
    trained_detector_checkpoint=None, trained_head_checkpoint=None,
    initialization_component='zero_update_backbone_only_detector',
    original_trainable_detector_parameters=True, original_backbone_freeze_policy=True,
    native_bn_training=True, strong_augmentation_stop_epoch=72,
    ema_update_semantics='every attempted batch, including AMP skips')


def validate_full120_protocol(cfg, variant):
    if cfg.epochs != 120 or variant != 'sampling':
        raise ValueError('Expected fresh sampling-based 120-epoch training')
    # Reuse every original protocol check; only the requested epoch budget differs.
    cfg.epochs = 80
    try:
        NATIVE_VALIDATE(cfg, variant)
    finally:
        cfg.epochs = 120


def install_fresh_content_heads(model):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        bridge = install_boundary_point_content(model)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        bridge.point_head = BoundaryPointContentReconstruction()
    bridge.point_head.aggregation_order = 'pooled'
    if (sum(p.numel() for p in bridge.head.parameters()) != 75936
            or sum(p.numel() for p in bridge.point_head.parameters()) != 45312
            or any(bool(layer.weight.count_nonzero()) for layer in bridge.head.content_out)
            or bool(bridge.point_head.content_out.count_nonzero())):
        raise ValueError('Expected fresh 75936/45312-parameter heads with zero outputs')
    return bridge


def build_fresh_model(config, initialization, variant='sampling'):
    # The native builder owns the strict zero-update initialization checks. Its
    # temporary validator is restored before optimizers, loaders or threads exist.
    previous_validate = native.validate_protocol
    native.validate_protocol = validate_full120_protocol
    try:
        cfg, model, provenance = native.build_fresh_model(config, initialization, variant)
    finally:
        native.validate_protocol = previous_validate
    if provenance['state_tensors'] != 1272:
        raise ValueError('Expected the original 1272-tensor detector initialization')
    install_fresh_content_heads(model)
    if len(model.state_dict()) != 1292:
        raise ValueError('Expected 1272 original + 12 original-content + 8 pooled-content tensors')
    provenance.update(content_head_seed=0, pooled_head_seed=1,
        content_head_parameters=75936, pooled_head_parameters=45312,
        combined_state_tensors=1292, content_head_initialization='fresh_zero_output',
        pooled_head_initialization='fresh_zero_output', aggregation_order='pooled',
        content_weights_from_probe=False, epochs=120, training_protocol=POLICY)
    return cfg, model, provenance


class PooledFull120Solver(single.BoundaryContentSolver):
    observe_pooled_preflight = False

    def train(self):
        super().train()
        raw = dist_utils.de_parallel(self.model)
        bridge, ema_bridge = raw.boundary_content, self.ema.module.boundary_content
        if (not bridge.point_enabled or not ema_bridge.point_enabled
                or bridge.point_head.aggregation_order != 'pooled'
                or ema_bridge.point_head.aggregation_order != 'pooled'
                or bridge.point_head is ema_bridge.point_head
                or bridge.point_head.content_out.data_ptr() == ema_bridge.point_head.content_out.data_ptr()):
            raise ValueError('Expected enabled pooled heads with independent raw/EMA state')
        if (self.optimizer.state or self.last_epoch != -1 or self.ema.updates != 0
                or self.scaler.get_scale() != 256.
                or self.lr_warmup_scheduler.last_step != 0 or self.lr_scheduler.last_epoch != 0):
            raise ValueError('Full120 must start with fresh optimizer, scaler, EMA and schedulers')
        if any(not torch.equal(value, self.ema.module.state_dict()[key])
               for key, value in raw.state_dict().items()):
            raise ValueError('Fresh raw and EMA tensors differ')
        if len(self.train_dataloader) != 404:
            raise ValueError('Expected 404 attempted updates per epoch')
        if dist_utils.is_main_process():
            write_json(self.output_dir/'gradient_protocol.json', POLICY)
        if self.observe_pooled_preflight:
            self.point_inputs = None
            self.pooled_preflight_steps = []
            self.c_calls = 0
            raw.register_forward_pre_hook(self.reset_c_count)
            raw.frontend.register_forward_hook(self.count_c_call)
            raw.register_forward_hook(self.check_c_count)
            bridge.point_head.register_forward_pre_hook(self.capture_point_inputs)

    def reset_c_count(self, *_args):
        self.c_calls = 0

    def count_c_call(self, *_args):
        self.c_calls += 1

    def check_c_count(self, *_args):
        if self.c_calls != 1:
            raise RuntimeError('Expected exactly one C selection per detector forward')

    def capture_point_inputs(self, _module, inputs):
        if not torch.is_grad_enabled():
            return
        self.point_inputs = dict(query=inputs[0], points=inputs[1], evidence=inputs[3])
        for value in self.point_inputs.values():
            if not value.requires_grad:
                raise RuntimeError('Pooled content query/points/evidence must remain live')
            value.retain_grad()

    def prepare_sampling_gradient(self, _criterion, _inputs, losses):
        if not torch.is_grad_enabled() or not getattr(self, 'preflight_observe_content', False):
            return super().prepare_sampling_gradient(_criterion, _inputs, losses)
        route = self.sampling_route
        if route.pending is not None:
            raise RuntimeError('Previous sampler gradient was not consumed')
        bridge = dist_utils.de_parallel(self.model).boundary_content
        scale = self.scaler.get_scale()
        route.preparing = True
        try:
            # One diagnostic traversal replaces the original traversal, avoiding
            # a second full detector autograd pass and its peak memory cost.
            gradients = torch.autograd.grad((losses['loss_bbox']+losses['loss_giou'])*scale,
                [route.weight, *[layer.weight for layer in bridge.head.content_out],
                 bridge.point_head.content_out], retain_graph=True)
        finally:
            route.preparing = False
        route.pending = gradients[0].detach()
        route.last_target = route.pending
        content_gradients = [gradient.detach().float()/scale for gradient in gradients[1:]]
        if not all(bool(torch.isfinite(gradient).all()) for gradient in content_gradients):
            raise RuntimeError('Content final-localization gradients are not finite')
        self.preflight_content_localization_norm = float(sum(
            gradient.square().sum() for gradient in content_gradients[:3]).sqrt())
        self.preflight_pooled_localization_norm = float(content_gradients[3].norm())
        if self.point_inputs is not None:
            # Report the subsequent full-loss backward, not accumulated diagnostics.
            for value in self.point_inputs.values():
                value.grad = None

    def record_step(self, *_args):
        super().record_step(*_args)
        if not self.observe_pooled_preflight:
            return
        bridge = dist_utils.de_parallel(self.model).boundary_content
        head = bridge.point_head
        head_norm = single.gradient_norm(head.parameters())
        output_norm = single.gradient_norm([head.content_out])
        if head_norm <= 0 or output_norm <= 0:
            raise RuntimeError('Pooled head received no full-loss gradient')
        flat = torch.cat([p.grad.detach().flatten() for p in head.parameters()])
        expected = flat.clone()
        torch.distributed.all_reduce(expected)
        expected /= dist_utils.get_world_size()
        torch.testing.assert_close(flat, expected, atol=1e-7, rtol=1e-5)
        input_norms = {}
        for key, value in self.point_inputs.items():
            if value.grad is None or not bool(torch.isfinite(value.grad).all()):
                raise RuntimeError(f'Missing or nonfinite live {key} gradient')
            input_norms[key] = float((value.grad.detach().float()/self.scaler.get_scale()).norm())
        self.point_inputs = None
        condition_norm = single.gradient_norm(list(head.query_condition.parameters())+
            list(head.evidence_condition.parameters())+list(head.condition.parameters())+[head.content_in])
        stats = single.content_diagnostics(dist_utils.de_parallel(self.model))
        if not stats.get('dn_exact') or stats.get('native_grid_sample_calls') != 3 or self.c_calls != 1:
            raise RuntimeError('Pooled head changed DN, C count or native sampling count')
        row = dict(step=self.successful_updates, pooled_gradient_norm=head_norm,
            pooled_output_gradient_norm=output_norm, pooled_condition_input_gradient_norm=condition_norm,
            pooled_final_localization_gradient_norm=self.preflight_pooled_localization_norm,
            live_input_gradient_norms=input_norms, c_calls=self.c_calls,
            native_grid_sample_calls=3, dn_exact=True, ddp_pooled_gradients_equal=True,
            pooled_output_weight_norm=float(head.content_out.detach().float().norm()))
        self.pooled_preflight_steps.append(row)
        if self.successful_updates == 3:
            if (row['pooled_output_weight_norm'] <= 0 or not any(
                    item['pooled_final_localization_gradient_norm'] > 0
                    and item['pooled_condition_input_gradient_norm'] > 0
                    and all(value > 0 for value in item['live_input_gradient_norms'].values())
                    for item in self.pooled_preflight_steps[1:])):
                raise RuntimeError('Pooled head lacks a live final-localization/conditioning path after updates')
            write_json(self.output_dir.parent/f'pooled_preflight_rank{dist_utils.get_rank()}.json',
                dict(passed=True, rank=dist_utils.get_rank(), steps=self.pooled_preflight_steps,
                    ema_pooled_head_independent=True, aggregation_order='pooled'))

    def evaluate_components(self, epoch):
        results = {}
        for name, model in (('raw', dist_utils.de_parallel(self.model)), ('ema', self.ema.module)):
            parameters = list(model.parameters())
            flags = [p.requires_grad for p in parameters]
            try:
                model.requires_grad_(False)
                results[name], _ = evaluate(model, self.criterion, self.postprocessor,
                    self.val_dataloader, self.evaluator, self.device, epoch, use_wandb=False)
            finally:
                for parameter, flag in zip(parameters, flags):
                    parameter.requires_grad_(flag)
            values = results[name]['coco_eval_bbox']
            if len(values) != 12 or not all(torch.isfinite(torch.tensor(value)) for value in values):
                raise RuntimeError('Expected twelve finite raw/EMA validation metrics')
        return results

    def run_epochs(self):
        best = dict(raw=float('-inf'), ema=float('-inf'))
        updates = skips = attempted = 0
        started = time.monotonic()
        for epoch in range(self.cfg.epochs):
            if self.last_epoch != epoch-1:
                raise RuntimeError('Training epoch lost continuity')
            self.train_dataloader.set_epoch(epoch)
            self.train_dataloader.sampler.set_epoch(epoch)
            stats = train_one_epoch(self.model, self.criterion, self.train_dataloader, self.optimizer,
                self.device, epoch, epochs=self.cfg.epochs, use_wandb=False,
                max_norm=self.cfg.clip_max_norm, print_freq=self.cfg.print_freq,
                ema=self.ema, scaler=self.scaler, lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer, output_dir=self.output_dir, log_optimizer_updates=True)
            actual, skipped = int(stats['optimizer_updates']), int(stats['optimizer_skipped_steps'])
            if actual+skipped != len(self.train_dataloader):
                raise RuntimeError('Unexpected epoch update budget')
            updates += actual
            skips += skipped
            attempted += len(self.train_dataloader)
            if self.lr_warmup_scheduler.finished():
                self.lr_scheduler.step()
            self.last_epoch = epoch
            if self.ema.updates != attempted or self.successful_updates != updates:
                raise RuntimeError('Optimizer/EMA counters lost continuity')
            metrics = self.evaluate_components(epoch)
            improved = {key: metrics[key]['coco_eval_bbox'][0] > best[key] for key in best}
            for key in best:
                if improved[key]:
                    best[key] = metrics[key]['coco_eval_bbox'][0]
            record = dict(checkpoint_role=POLICY['method'], epoch=epoch, completed_epochs=epoch+1,
                data_epoch=epoch, native_last_epoch=self.last_epoch,
                metrics=metrics['ema'], raw_metrics=metrics['raw'], best_ap=dict(best),
                optimizer_updates=updates, skipped_updates=skips, attempted_updates=attempted,
                ema_updates=self.ema.updates, learning_rates=[g['lr'] for g in self.optimizer.param_groups],
                aggregation_order='pooled', stage2_rollback=False, train=stats,
                elapsed_seconds=time.monotonic()-started)
            if dist_utils.is_main_process():
                state = self.state_dict()
                state.update(record, initialization=self.provenance, training_protocol=POLICY)
                torch.save(state, self.output_dir/'last.pth')
                for key in best:
                    if improved[key]:
                        torch.save(state, self.output_dir/f'best_{key}.pth')
                del state
                with (self.output_dir/'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record, allow_nan=False)+'\n')
                write_json(self.output_dir/'status.json', dict(record,
                    status='completed' if epoch == self.cfg.epochs-1 else 'training'))
            torch.distributed.barrier()


def preflight(args):
    original = single.build_fresh_model, single.BoundaryContentSolver, single.POLICY
    single.build_fresh_model, single.BoundaryContentSolver, single.POLICY = (
        build_fresh_model, PooledFull120Solver, POLICY)
    PooledFull120Solver.observe_pooled_preflight = True
    try:
        single.preflight(args)
        # single.preflight already cleaned up the process group.
        if int(os.environ.get('RANK', '0')) == 0:
            output = Path(args.output_dir)
            extra = [json.loads((output/f'pooled_preflight_rank{rank}.json').read_text())
                     for rank in range(8)]
            if not all(item['passed'] for item in extra):
                raise RuntimeError('Pooled preflight failed')
            report = json.loads((output/'preflight.json').read_text())
            report.update(pooled_head_passed=True, pooled_ranks=extra, protocol=POLICY)
            write_json(output/'preflight.json', report)
    finally:
        single.build_fresh_model, single.BoundaryContentSolver, single.POLICY = original
        PooledFull120Solver.observe_pooled_preflight = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--initialization', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--phase', choices=('preflight', 'train'), required=True)
    args = parser.parse_args()
    if args.phase == 'preflight':
        preflight(args)
        return
    output = Path(args.output_dir).resolve()
    report = json.loads((output.parent/'preflight.json').read_text())
    if (not report.get('passed') or not report.get('pooled_head_passed')
            or len(report.get('ranks', [])) != 8 or len(report.get('pooled_ranks', [])) != 8):
        raise RuntimeError('The three-step eight-GPU pooled preflight must pass before fresh training')
    dist_utils.setup_distributed(seed=0)
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Expected one complete eight-GPU node')
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            write_json(output/'status.json', dict(status='initializing', completed_epochs=0))
        torch.distributed.barrier()
        cfg, _model, provenance = build_fresh_model(args.config, args.initialization)
        for key, value in dict(output_dir=str(output), summary_dir=str(output/'summary'),
                               device='cuda', seed=0).items():
            setattr(cfg, key, value)
            cfg.yaml_cfg[key] = value
        solver = PooledFull120Solver(cfg)
        solver.provenance = provenance
        solver.train()
        if dist_utils.is_main_process():
            (output/'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
            write_json(output/'provenance.json', dict(provenance, world_size=8,
                total_batch_size=16, validation_total_batch_size=32,
                native_fit_used=False, stage2_rollback=False, preflight_state_discarded=True))
        solver.run_epochs()
        if solver.last_epoch != 119:
            raise RuntimeError('Fresh training did not complete 120 consecutive epochs')
    except BaseException as error:
        failed = True
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=True)
            write_json(output/'failure.json', dict(error=f'{type(error).__name__}: {error}'))
        raise
    finally:
        single.cleanup(failed)


if __name__ == '__main__':
    main()
