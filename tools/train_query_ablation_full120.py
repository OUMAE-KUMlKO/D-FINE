#!/usr/bin/env python3
"""Train the C+Q or Q-only ablation from the shared zero-step detector."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch
from torch.nn import functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.misc import dist_utils
from src.solver.det_engine import evaluate, train_one_epoch
from tools import train_query_boundary_content_full80 as single
from tools import train_query_full80 as native
from tools.train_boundary_query import write_json
from tools.train_g5_wide_evidence_full120 import (
    advance_epoch_scheduler, capture_rank_rng, evaluation_parameters, install_late_cosine_scheduler,
)

SCHEDULE = dict(lr_decay_start=72, lr_decay_end=120, lr_min_factor=.1,
                save_every_epoch=True, stage2_rollback=False)
RESOLUTIONS = (800, 640, 800)


def training_protocol(variant):
    if variant not in ('cq', 'q'):
        raise ValueError('Expected cq or q')
    return dict(method=f'{variant}_only_scratch120', variant=variant, g5=False, seed=0,
                encoder_candidates=1200 if variant == 'cq' else 300,
                query_selection='boundary_rescore' if variant == 'cq' else 'native_top300',
                content_head_parameters=75936, content_gradient='all_original_weighted_losses',
                sampling_gradient='final_loss_bbox_plus_giou', ddf=False, epochs=120,
                decoder_layers=6, ordinary_queries=300, scheduler_clock='completed_epochs',
                ema_clock='attempt', augmentation_stop_epoch=72, **SCHEDULE)


def validate_protocol(cfg, variant):
    data = cfg.yaml_cfg
    protocol = training_protocol(variant)
    if (cfg.epochs != 120 or data.get('query_ablation') != dict(variant=protocol['variant'], g5=False)
            or data.get('query_ablation_training') != SCHEDULE):
        raise ValueError('Unexpected ablation variant or 120-epoch training schedule')
    decoder = data['DFINETransformer']
    if (decoder.get('query_select_method', 'default') != 'default'
            or decoder.get('learn_query_content') or decoder.get('pre_reference_grad')):
        raise ValueError('Expected native encoder classification selection and detached inputs')
    with patch.object(cfg, 'epochs', 80):
        ORIGINAL_VALIDATE(cfg, 'sampling')


ORIGINAL_VALIDATE = native.validate_protocol


def build_fresh_model(config, initialization, variant):
    from tools.query_ablation_no_g5 import configure_query_ablation

    with patch.object(native, 'validate_protocol', lambda cfg, _: validate_protocol(cfg, variant)):
        cfg, source, provenance = native.build_fresh_model(config, initialization, 'sampling')
    original = set(source.state_dict())
    if len(original) != 1272:
        raise ValueError('Expected 1272 strictly loaded zero-update tensors')
    model = configure_query_ablation(source, variant)
    cfg._model = model
    keys = set(model.state_dict())
    if any(key.startswith('refiner.') for key in keys) or getattr(model, 'refiner', None) is not None:
        raise ValueError('The ablation must remove the full G5 refiner')
    if variant == 'q' and any(key.startswith('frontend.') and not key.startswith('frontend.projection.')
                              for key in keys):
        raise ValueError('Q-only should retain only the evidence projection in its frontend')
    head = model.boundary_content.head
    if (sum(p.numel() for p in head.parameters()) != 75936
            or any(layer.weight.count_nonzero() for layer in head.content_out)
            or model.first_sampling_head.projection.weight.count_nonzero()):
        raise ValueError('Expected zero-output first sampling and boundary content')
    provenance.update(variant=variant, initialization_variant='sampling', source_state_tensors=len(original),
        state_tensors=len(keys), retained_common_state_tensors=len(keys & original),
        discarded_keys=sorted(original - keys), added_keys=sorted(keys - original),
        content_head_seed=0, training_protocol=training_protocol(variant))
    return cfg, model, provenance


class QueryAblationSolver(single.BoundaryContentSolver):
    def train(self):
        super().train()
        self.protocol = training_protocol(self.cfg.yaml_cfg['query_ablation']['variant'])
        raw = dist_utils.de_parallel(self.model)
        ema = self.ema.module
        ema_state = ema.state_dict()
        if (raw.boundary_content is ema.boundary_content or
                any(v.numel() and (v.data_ptr() == ema_state[k].data_ptr() or not torch.equal(v, ema_state[k]))
                    for k, v in raw.state_dict().items())):
            raise RuntimeError('Expected independent and identical raw and EMA models')
        if (self.optimizer.state or self.last_epoch != -1 or self.ema.updates != 0
                or self.scaler.get_scale() != 256 or self.lr_warmup_scheduler.last_step != 0
                or self.lr_scheduler.last_epoch != 0 or len(self.train_dataloader) != 404):
            raise RuntimeError('Unexpected startup counters or attempt budget')
        self.lr_scheduler = install_late_cosine_scheduler(self.optimizer, self.lr_warmup_scheduler, self.cfg)
        if dist_utils.is_main_process():
            write_json(self.output_dir / 'gradient_protocol.json', self.protocol)

    def evaluate_components(self, epoch):
        results = {}
        for name, model in (('raw', dist_utils.de_parallel(self.model)), ('ema', self.ema.module)):
            with evaluation_parameters(model):
                results[name], _ = evaluate(model, self.criterion, self.postprocessor,
                    self.val_dataloader, self.evaluator, self.device, epoch, use_wandb=False)
            values = results[name]['coco_eval_bbox']
            if len(values) != 12 or not all(math.isfinite(value) for value in values):
                raise RuntimeError('Expected twelve finite metrics for both raw and EMA')
        return results

    def save_checkpoints(self, record, improved):
        rank_rng = dist_utils.all_gather(capture_rank_rng(self))
        if dist_utils.is_main_process():
            state = self.state_dict()
            state.update(record, initialization=self.provenance, training_protocol=self.protocol, rank_rng=rank_rng)
            for filename in [f'epoch_{self.last_epoch + 1:03d}.pth', 'last.pth',
                             *[f'best_{name}.pth' for name, better in improved.items() if better]]:
                torch.save(state, self.output_dir / filename)

    def run_epochs(self):
        best = dict(raw=float('-inf'), ema=float('-inf'))
        updates = skips = attempted = 0
        started = time.monotonic()
        for epoch in range(self.cfg.epochs):
            if self.last_epoch != epoch - 1:
                raise RuntimeError('Training epoch lost continuity')
            self.train_dataloader.set_epoch(epoch)
            self.train_dataloader.sampler.set_epoch(epoch)
            start_lrs = [group['lr'] for group in self.optimizer.param_groups]
            stats = train_one_epoch(self.model, self.criterion, self.train_dataloader, self.optimizer,
                self.device, epoch, epochs=self.cfg.epochs, use_wandb=False,
                max_norm=self.cfg.clip_max_norm, print_freq=self.cfg.print_freq,
                ema=self.ema, scaler=self.scaler, lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer, output_dir=self.output_dir, log_optimizer_updates=True)
            end_lrs = [group['lr'] for group in self.optimizer.param_groups]
            actual, skipped = int(stats['optimizer_updates']), int(stats['optimizer_skipped_steps'])
            if actual + skipped != len(self.train_dataloader):
                raise RuntimeError('Unexpected epoch update budget')
            updates += actual
            skips += skipped
            attempted += len(self.train_dataloader)
            advance_epoch_scheduler(self.lr_scheduler, self.lr_warmup_scheduler)
            self.last_epoch = epoch
            if (self.lr_scheduler.last_epoch != epoch + 1 or self.ema.updates != attempted
                    or self.successful_updates != updates):
                raise RuntimeError('Optimizer, EMA or scheduler counters lost continuity')
            metrics = self.evaluate_components(epoch)
            improved = {name: metrics[name]['coco_eval_bbox'][0] > best[name] for name in best}
            for name in best:
                best[name] = max(best[name], metrics[name]['coco_eval_bbox'][0])
            record = dict(checkpoint_role=self.protocol['method'], epoch=epoch, completed_epochs=epoch + 1,
                variant=self.protocol['variant'], g5=False,
                data_epoch=epoch, native_last_epoch=self.last_epoch, metrics=metrics['ema'],
                raw_metrics=metrics['raw'], best_ap=dict(best), optimizer_updates=updates,
                skipped_updates=skips, attempted_updates=attempted, ema_updates=self.ema.updates,
                learning_rates=[group['lr'] for group in self.optimizer.param_groups],
                training_start_learning_rates=start_lrs, training_end_learning_rates=end_lrs,
                stage2_rollback=False, train=stats,
                elapsed_seconds=time.monotonic() - started)
            self.save_checkpoints(record, improved)
            if dist_utils.is_main_process():
                with (self.output_dir / 'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record, allow_nan=False) + '\n')
                write_json(self.output_dir / 'status.json', dict(record,
                    status='completed' if epoch == self.cfg.epochs - 1 else 'training'))
            torch.distributed.barrier()

def preflight(args):
    dist_utils.setup_distributed(seed=0)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Preflight requires eight GPU ranks')
        cfg, model, provenance = build_fresh_model(args.config, args.initialization, args.variant)
        cfg.output_dir = str(output/'probe_runtime')
        cfg.summary_dir = str(output/'probe_runtime/summary')
        cfg.device = 'cuda'
        solver = QueryAblationSolver(cfg)
        solver.train()
        solver.preflight_observe_content = True
        raw = dist_utils.de_parallel(solver.model)
        head = raw.boundary_content.head
        sampler = raw.first_sampling_head.projection.weight
        initial_sampler = sampler.detach().clone()
        initial_outputs = [layer.weight.detach().clone() for layer in head.content_out]
        ema = solver.ema.module
        if (ema.boundary_content is raw.boundary_content or ema.boundary_content.head is head
                or next(ema.boundary_content.head.parameters()).data_ptr() == next(head.parameters()).data_ptr()):
            raise RuntimeError('EMA content reconstruction must be independent')
        solver.train_dataloader.set_epoch(0)
        solver.train_dataloader.sampler.set_epoch(0)
        iterator = iter(solver.train_dataloader)
        images, targets = next(iterator)
        images = F.interpolate(images.to(solver.device), size=(RESOLUTIONS[0], RESOLUTIONS[0]), mode='bilinear', align_corners=False)
        targets = [{key: value.to(solver.device) if isinstance(value, torch.Tensor) else value
                    for key, value in target.items()} for target in targets]
        raw.eval()
        # Native evaluation positional encodings are fixed at 640.
        eval_images = F.interpolate(images, size=(640, 640), mode="bilinear", align_corners=False)
        ema.eval()
        with evaluation_parameters(raw), torch.no_grad():
            on = raw(eval_images)
            identity = {}
            for label in ('content_off', 'sampling_off', 'raw_ema'):
                raw.boundary_content.enabled = label != 'content_off'
                raw.first_sampling_enabled = label != 'sampling_off'
                other = (ema if label == 'raw_ema' else raw)(eval_images)
                identity[label] = {key: torch.equal(on[key], other[key]) for key in ('pred_boxes', 'pred_logits')}
                if not all(identity[label].values()):
                    raise RuntimeError(f'Initial prediction identity failed for {label}')
            del on, other, eval_images
        sampling_dn = []
        def observe_sampling(event, payload):
            if event == 'first_attention':
                dn = payload['num_denoising']
                sampling_dn.append(dn > 0 and torch.equal(payload['original_locations'][:, :dn],
                                                          payload['locations'][:, :dn]))
        raw.first_sampling_observer = observe_sampling
        records = []
        solver.model.train()
        solver.criterion.train()
        for step, resolution in enumerate(RESOLUTIONS):
            if step:
                images, targets = next(iterator)
                images = F.interpolate(images.to(solver.device), size=(resolution, resolution), mode='bilinear', align_corners=False)
                targets = [{key: value.to(solver.device) if isinstance(value, torch.Tensor) else value
                            for key, value in target.items()} for target in targets]
            solver.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda'):
                predictions = solver.model(images, targets=targets)
            enc = predictions['enc_aux_outputs']
            candidates = enc[0]['pred_logits'].shape[1]
            if (('selected_indices' in predictions['enc_meta']) != (args.variant == 'cq')
                    or len(enc) != 1 or candidates != solver.protocol['encoder_candidates']
                    or enc[0]['pred_boxes'].shape[1] != candidates
                    or predictions['pred_logits'].shape[:2] != (2, 300)
                    or len(predictions['aux_outputs']) != 5 or len(predictions['dn_outputs']) != 6):
                raise RuntimeError('Unexpected encoder candidate, decoder, DN or batch dimensions')
            content_stats = single.content_diagnostics(raw)
            if (len(sampling_dn) != step + 1 or not sampling_dn[-1]
                    or content_stats['dn_queries'] <= 0 or not content_stats.get('dn_exact', False) or not content_stats.get('evidence_live', False)
                    or not content_stats.get('content_live', False)):
                raise RuntimeError('Expected unchanged DN prefix and live evidence/content gradients')
            with torch.autocast(device_type='cuda', enabled=False):
                losses = solver.criterion(predictions, targets, epoch=0, step=step,
                                          global_step=step, epoch_step=404)
            localization_norm = solver.preflight_content_localization_norm
            solver.scaler.scale(sum(losses.values())).backward()
            expected = solver.sampling_route.last_target.clone()
            torch.distributed.all_reduce(expected)
            expected /= dist_utils.get_world_size()
            torch.testing.assert_close(sampler.grad, expected, atol=1e-7, rtol=1e-5)
            expected_head = head.content_out[0].weight.grad.clone()
            torch.distributed.all_reduce(expected_head)
            expected_head /= dist_utils.get_world_size()
            torch.testing.assert_close(head.content_out[0].weight.grad, expected_head, atol=1e-7, rtol=1e-5)
            solver.scaler.unscale_(solver.optimizer)
            families = {}
            for prefix in ('backbone.', 'encoder.', 'decoder.', 'frontend.'):
                families[prefix] = single.gradient_norm(parameter for name, parameter in raw.named_parameters()
                                                 if name.startswith(prefix))
                if families[prefix] <= 0 and not (prefix == 'frontend.' and args.variant == 'q' and step == 0):
                    raise RuntimeError(f'No gradient for detector family {prefix}')
            head_norm = single.gradient_norm(head.parameters())
            if head_norm <= 0:
                raise RuntimeError('Content reconstruction head received no training gradient')
            sampler_norm = single.gradient_norm([sampler])
            condition_norm = single.gradient_norm(list(head.query_condition.parameters())+
                list(head.evidence_condition.parameters())+list(head.gates.parameters()))
            torch.nn.utils.clip_grad_norm_(solver.model.parameters(), .1)
            before = solver.successful_updates
            solver.scaler.step(solver.optimizer)
            solver.scaler.update()
            if solver.successful_updates != before+1:
                raise RuntimeError('Preflight update skipped')
            solver.ema.update(solver.model)
            solver.lr_warmup_scheduler.step()
            records.append(dict(step=step+1, resolution=resolution, encoder_candidates=candidates, sampler_localization_gradient_norm=sampler_norm,
                detector_gradient_norms=families, content_gradient_norm=head_norm,
                content_condition_gradient_norm=condition_norm,
                content_final_localization_gradient_norm=localization_norm,
                sampling_dn_exact=True, synchronized_sampler_gradient_matches=True, synchronized_content_gradient_matches=True,
                content_forward=content_stats))
            del predictions, losses, images, targets
        sampler_change = float((sampler.detach()-initial_sampler).abs().max())
        content_change = max(float((layer.weight.detach()-initial).abs().max())
                             for layer, initial in zip(head.content_out, initial_outputs))
        if (sampler_change <= 0 or content_change <= 0
                or not any(row['sampler_localization_gradient_norm'] > 0 for row in records[1:])
                or not any(row['content_final_localization_gradient_norm'] > 0 for row in records[1:])):
            raise RuntimeError('Expected sampler/content updates and a final-localization path')
        report = dict(passed=True, rank=dist_utils.get_rank(), steps=records,
            initial_detector_onoff_exact=identity, ema_head_independent=True, raw_ema_initial_state_exact=True,
            sampler_max_abs_change=sampler_change, content_output_max_abs_change=content_change,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            initialization=provenance, transient_state_discarded=True,
            batch_per_gpu=2, resolutions=list(RESOLUTIONS))
        write_json(output/f'preflight_rank{dist_utils.get_rank()}.json', report)
        ranks = dist_utils.all_gather(report)
        if dist_utils.is_main_process():
            write_json(output/'preflight.json', dict(passed=True, ranks=ranks, protocol=solver.protocol))
            print(json.dumps(dict(phase='preflight', passed=True, rank_count=len(ranks))), flush=True)
        del iterator
    except BaseException as error:
        failed = True
        write_json(output/f'preflight_failure_rank{dist_utils.get_rank()}.json', dict(error=repr(error)))
        raise
    finally:
        single.cleanup(failed)


def validate_preflight_report(report, variant):
    protocol = training_protocol(variant)
    ranks = report.get('ranks', [])
    if (not report.get('passed') or report.get('protocol') != protocol or len(ranks) != 8
            or {rank.get('rank') for rank in ranks} != set(range(8))):
        raise RuntimeError('Expected the matching eight-rank preflight')
    for rank in ranks:
        steps = rank.get('steps', [])
        if (not rank.get('passed') or len(steps) != 3
                or any(row.get('step') != i or row.get('resolution') != resolution
                       or row.get('encoder_candidates') != protocol['encoder_candidates']
                       for i, (row, resolution) in enumerate(zip(steps, RESOLUTIONS), 1))):
            raise RuntimeError('Expected three real updates at 800, 640 and 800 on every rank')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('cq', 'q'), required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--initialization', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--phase', choices=('preflight', 'train'), required=True)
    args = parser.parse_args()
    if args.phase == 'preflight':
        preflight(args)
        return
    output = Path(args.output_dir).resolve()
    report = json.loads((output.parent / 'preflight.json').read_text())
    validate_preflight_report(report, args.variant)
    dist_utils.setup_distributed(seed=0)
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Expected one complete eight-GPU node')
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            write_json(output / 'status.json', dict(status='initializing', completed_epochs=0, variant=args.variant, g5=False))
        torch.distributed.barrier()
        cfg, _model, provenance = build_fresh_model(args.config, args.initialization, args.variant)
        for key, value in dict(output_dir=str(output), summary_dir=str(output / 'summary'), device='cuda', seed=0).items():
            setattr(cfg, key, value)
            cfg.yaml_cfg[key] = value
        solver = QueryAblationSolver(cfg)
        solver.provenance = provenance
        solver.train()
        if dist_utils.is_main_process():
            (output / 'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
            write_json(output / 'provenance.json', dict(provenance, world_size=8,
                total_batch_size=16, validation_total_batch_size=32,
                native_fit_used=False, stage2_rollback=False, preflight_state_discarded=True))
        solver.run_epochs()
        if solver.last_epoch != 119:
            raise RuntimeError('Training did not complete 120 consecutive epochs')
    except BaseException as error:
        failed = True
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=True)
            write_json(output / 'failure.json', dict(error=f'{type(error).__name__}: {error}'))
        raise
    finally:
        single.cleanup(failed)


if __name__ == '__main__':
    main()
