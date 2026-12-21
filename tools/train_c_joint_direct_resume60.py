#!/usr/bin/env python3
"""Direct 120-epoch joint C training, wide shared G5 and full Q from the first batch."""
import argparse
from contextlib import contextmanager, ExitStack
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from src.solver.det_engine import evaluate, train_one_epoch
from tools import train_query_boundary_content_full80 as single
from tools import train_query_full80 as native
from tools.g5_cache_diagnostic import G5CacheDiagnostic
from tools.g5_wide_band import WideBandEvidence
from tools.train_boundary_query import write_json
from tools.train_c_level_stage2 import LevelContext, LevelSelection, measure, restore_rng, with_prior
from tools.c_level_query_prior import load_query_prior
from tools.c_claim_rank import load_claim_rank, claim_rank
from tools.c_level_query_prior import query_prior
from tools.c_scene_confidence import scene_confidence
from tools.c_joint_direct import check_projection_group,clip_detector,Probe
from tools.c_joint_recovery import Guard

NATIVE_VALIDATE = native.validate_protocol
ENCODER_PARTS = ('projection', 'strip_encoder', 'edge_fusion')
SETTINGS = dict(cache_mode='shared_evidence', checkpoint_encoding=True,
                lr_decay_start=72, lr_decay_end=120, lr_min_factor=.1)
WIDE_SETTINGS = dict(evidence_mode='wide_band', step_px=2., wide_chunk_size=128,
                     buckets=[32, 64, 128], dynamic_image_size=True)
PREFLIGHT_RESOLUTIONS = (800, 640, 800)
POLICY = dict(single.POLICY, method='c_joint_direct_scratch120', projection_lr=5e-5, projection_clip=.1, projection_gradients='pool and Q from the first batch', epochs=120,
    selection='W1 admission, level C, dynamic stride boundaries and pixel sizes from epoch 1',
    prior_weights=load_query_prior('cpu', source='W1').tolist(),
    claim_weights=load_claim_rank('cpu').tolist(),
    training_prior='admission only', evaluation_prior='W1 after LQE, then per-class competition',
    checkpoint_selection='scene AP, eligible epochs 1 through 120', scene_calibration='native 25135 after Top300',
    **SETTINGS, **WIDE_SETTINGS, stage2_rollback=False, native_fit_used=False,
    shared_evidence_detached=False, unused_later_encoders_frozen=True,
    pretrained_detector_loaded=False, save_every_epoch=True,
    scheduler_clock='completed_epochs', augmentation_stop_epoch=72)


class DynamicWideBandEvidence(WideBandEvidence):
    """Use each input's pixel dimensions through its immediate backward pass.

    Training is sequential: backward must finish before the next model forward.
    Keep the current size after forward so checkpoint recomputation uses it too.
    """

    def __enter__(self):
        super().__enter__()
        try:
            original_forward = self.model.forward
            head_module = sys.modules[type(self.heads[0]).__module__]
            original_encode = head_module.encode_distribution_candidates
            encoders = tuple(head.strip_encoder for head in self.heads)
            self.stats.update(dynamic_image_size=True, input_image_sizes={}, encoding_image_sizes={},
                              last_input_image_size=None, last_encoding_image_size=None)

            def forward(*args, **kwargs):
                images = args[0] if args else kwargs.get('images', kwargs.get('x'))
                if not isinstance(images, torch.Tensor) or images.ndim != 4:
                    raise ValueError('Dynamic wide evidence requires a BCHW image tensor')
                self.image_size = tuple(images.shape[-2:])
                size = list(self.image_size)
                self.stats.update(image_size=size, last_input_image_size=size)
                key = 'x'.join(map(str, self.image_size))
                counts = self.stats['input_image_sizes']
                counts[key] = counts.get(key, 0) + 1
                return original_forward(*args, **kwargs)

            def encode(*args, **kwargs):
                strip_encoder = args[4] if len(args) > 4 else kwargs['strip_encoder']
                if strip_encoder in encoders:
                    self.stats['last_encoding_image_size'] = list(self.image_size)
                    key = 'x'.join(map(str, self.image_size))
                    counts = self.stats['encoding_image_sizes']
                    counts[key] = counts.get(key, 0) + 1
                return original_encode(*args, **kwargs)

            self._replace(self.model, 'forward', forward)
            self._replace(head_module, 'encode_distribution_candidates', encode)
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self


class _WideTrainingDiagnostic:
    def __init__(self, cache, band):
        self.cache, self.band = cache, band

    def report(self):
        return dict(self.cache.report(), wide_band=self.band.report(),
                    cache_count_scope='forward only',
                    wide_band_count_scope='forward and backward recompute')


@contextmanager
def wide_training_context(model, checkpoint_encoding=True):
    with DynamicWideBandEvidence(model, WIDE_SETTINGS['step_px'],
            buckets=WIDE_SETTINGS['buckets'], wide_chunk_size=WIDE_SETTINGS['wide_chunk_size'],
            collect_stats=False) as band, \
            G5CacheDiagnostic(model, 'shared_evidence', checkpoint_encoding=checkpoint_encoding) as cache:
        yield _WideTrainingDiagnostic(cache, band)


def learning_rate_factor(completed_epochs):
    if completed_epochs <= 72:
        return 1.
    return .1 + .9 * (1 + math.cos(math.pi * min(completed_epochs - 72, 48) / 48)) / 2


def install_late_cosine_scheduler(optimizer, warmup, cfg):
    # LambdaLR's constructor applies f(0), which would otherwise erase step-zero
    # warmup. The warmup keeps its original end values and points at the new object.
    current = [group['lr'] for group in optimizer.param_groups]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    for group, value in zip(optimizer.param_groups, current):
        group['lr'] = value
    scheduler._last_lr = current
    warmup.lr_scheduler = scheduler
    cfg._lr_scheduler = scheduler
    return scheduler


def advance_epoch_scheduler(scheduler, warmup):
    current = [group['lr'] for group in scheduler.optimizer.param_groups]
    scheduler.step()
    if not warmup.finished():
        # The first epoch has 404 attempts; the native 500-step warmup continues.
        for group, value in zip(scheduler.optimizer.param_groups, current):
            group['lr'] = value
        scheduler._last_lr = current


def freeze_unused_encoders(model):
    model.checkpoint_strips = False
    count = 0
    for head in model.refiner.heads[1:]:
        for name in ENCODER_PARTS:
            module = getattr(head, name)
            count += sum(parameter.numel() for parameter in module.parameters())
            module.requires_grad_(False)
    return count


def validate_protocol(cfg, variant):
    if cfg.epochs != 120 or variant != 'sampling':
        raise ValueError('Expected a fresh 120-epoch sampling detector')
    if any(cfg.yaml_cfg.get('g5_shared_training', {}).get(key) != value
           for key, value in SETTINGS.items()):
        raise ValueError('Unexpected shared G5 cache or late-cosine schedule settings')
    if any(cfg.yaml_cfg.get('g5_wide_training', {}).get(key) != value
           for key, value in WIDE_SETTINGS.items()):
        raise ValueError('Unexpected wide G5 evidence or dynamic image-size settings')
    cfg.epochs = 80
    try:
        NATIVE_VALIDATE(cfg, variant)
    finally:
        cfg.epochs = 120


def build_fresh_model(config, initialization, variant='sampling'):
    if G5CacheDiagnostic._owner is not None or WideBandEvidence._owner is not None:
        raise RuntimeError('Fresh models must be constructed before installing evidence contexts')
    previous = native.validate_protocol
    native.validate_protocol = validate_protocol
    try:
        cfg, model, provenance = single.build_fresh_model(config, initialization, variant)
    finally:
        native.validate_protocol = previous
    if provenance['state_tensors'] != 1272 or len(model.state_dict()) != 1284:
        raise ValueError('Expected 1272 original tensors plus the 12 fresh content tensors')
    if getattr(model.boundary_content, 'point_head', None) is not None:
        raise ValueError('This experiment must not install a point-content head')
    frozen = freeze_unused_encoders(model)
    if frozen != 249920:
        raise ValueError(f'Unexpected later G5 encoder parameter count: {frozen}')
    provenance.update(epochs=120, cache_mode='shared_evidence', checkpoint_encoding=True,
        **WIDE_SETTINGS,
        frozen_unused_encoder_parameters=frozen, training_protocol=POLICY,
        model_definition_source=str(ROOT))
    return cfg, model, provenance


def validate_cache_counts(report):
    forwards = report['forwards']
    if report['mode'] != 'shared_evidence' or forwards <= 0 or len(report['layers']) != 6:
        raise RuntimeError('Expected a complete shared-evidence detector forward')
    for index, layer in enumerate(report['layers']):
        if (layer['head_calls'] != forwards or layer['query_projection_calls'] != forwards
                or layer['score_head_calls'] <= 0):
            raise RuntimeError(f'G5 layer {index} did not execute its own query readout')
        if index == 0:
            if (layer['projection_calls'] != forwards or layer['encode_calls'] != forwards
                    or layer['grid_builds'] != forwards):
                raise RuntimeError('First G5 must build and encode evidence exactly once per forward')
        elif (any(layer[key] for key in ('projection_calls', 'encode_calls', 'grid_builds',
                                        'grid_sample_calls', 'strip_encoder_calls', 'edge_fusion_calls'))
              or layer['projection_skips'] != forwards or layer['evidence_cache_hits'] != forwards
              or layer['grid_cache_hits'] != forwards):
            raise RuntimeError(f'Unused G5 layer {index} encoder executed or failed to reuse evidence')
    wide = report['wide_band']
    if (wide['forwards'] != forwards or wide['encode_calls'] < forwards
            or not wide['dynamic_image_size']
            or wide['last_input_image_size'] != wide['last_encoding_image_size']
            or wide['image_size'] != wide['last_input_image_size']
            or sum(wide['input_image_sizes'].values()) != forwards
            or set(wide['encoding_image_sizes']) != set(wide['input_image_sizes'])
            or any(wide['encoding_image_sizes'][size] < count
                   for size, count in wide['input_image_sizes'].items())):
        raise RuntimeError('Wide encoding must follow each forward image size, including recomputation')
    return report


@contextmanager
def evaluation_parameters(model):
    """Match EMA/native evaluation inference paths, then restore training flags."""
    parameters = list(model.parameters())
    flags = [parameter.requires_grad for parameter in parameters]
    try:
        model.requires_grad_(False)
        yield
    finally:
        for parameter, flag in zip(parameters, flags):
            parameter.requires_grad_(flag)


def initial_prediction_comparisons(baseline, wide, content_off, ema):
    comparisons = {}
    for name, first, second in (('baseline_wide', baseline, wide),
            ('content_on_off', wide, content_off), ('raw_ema', wide, ema)):
        comparisons[name] = {key: dict(exact=bool(torch.equal(first[key], second[key])),
            max_abs_diff=float((first[key] - second[key]).abs().max()))
            for key in ('pred_boxes', 'pred_logits')}
    return comparisons


def capture_rank_rng(solver):
    return dict(rank=dist_utils.get_rank(), python=random.getstate(), numpy=np.random.get_state(),
        torch_cpu=torch.get_rng_state(),
        torch_cuda=torch.cuda.get_rng_state(solver.device).cpu()
            if torch.device(solver.device).type == 'cuda' else None,
        train_loader_generator=solver.train_dataloader.generator.get_state(),
        val_loader_generator=solver.val_dataloader.generator.get_state())


class DirectSelection(LevelContext):
    members=0
    def choose(self,module,args,out):
        updated=super().choose(module,args,out)
        original=out['pool']['selected_local']
        chosen=updated['pool']['selected_local']
        with torch.no_grad():
            seen=torch.zeros_like(out['pool']['ids'],dtype=torch.bool).scatter_(1,original,True)
            self.members+=int((~seen.gather(1,chosen)).sum())
            ordered=updated['pool']['ids'].gather(1,chosen).sort(1).values
            if chosen.shape!=(2,300) or (ordered[:,1:]==ordered[:,:-1]).any():
                raise RuntimeError('Expected 300 unique queries per training image')
        return updated

class WideEvidenceFull120Solver(single.BoundaryContentSolver):
    def train(self):
        if G5CacheDiagnostic._owner is not None or WideBandEvidence._owner is not None:
            raise RuntimeError('EMA must be constructed before installing any G5 evidence closure')
        super().train()
        raw = dist_utils.de_parallel(self.model)
        ema = self.ema.module
        if (raw.checkpoint_strips or ema.checkpoint_strips
                or raw.boundary_content is ema.boundary_content
                or next(raw.parameters()).data_ptr() == next(ema.parameters()).data_ptr()
                or 'forward' in vars(raw) or 'forward' in vars(ema)):
            raise RuntimeError('Expected independent raw/EMA models without temporary forward closures')
        if (self.optimizer.state or self.last_epoch != -1 or self.ema.updates != 0
                or self.scaler.get_scale() != 256. or self.lr_warmup_scheduler.last_step != 0
                or self.lr_scheduler.last_epoch != 0 or len(self.train_dataloader) != 404):
            raise ValueError('Expected fresh optimizer/EMA/scaler/schedulers and 404 attempts per epoch')
        if any(not torch.equal(value, ema.state_dict()[key]) for key, value in raw.state_dict().items()):
            raise RuntimeError('Fresh raw and EMA tensors differ')
        assigned = {id(p) for group in self.optimizer.param_groups for p in group['params']}
        for head in raw.refiner.heads[1:]:
            for name in ENCODER_PARTS:
                if any(p.requires_grad or id(p) in assigned for p in getattr(head, name).parameters()):
                    raise RuntimeError('Unused later encoders entered the optimizer')
        self.lr_scheduler = install_late_cosine_scheduler(
            self.optimizer, self.lr_warmup_scheduler, self.cfg)
        check_projection_group(raw,self.optimizer)
        self.active_diagnostic = None
        self.c_selector = LevelSelection.load('level').to(self.device)
        self.c_weight = load_query_prior(self.device, source='W1')
        if raw.frontend.num_queries != 300 or raw.frontend.pool_size != 1200 or self.criterion.weight_dict.get('loss_ddf', 0.):
            raise ValueError('Expected C 1200 to 300 and DDF off')
        if dist_utils.is_main_process():
            write_json(self.output_dir / 'gradient_protocol.json', POLICY)

    def record_step(self, *_args):
        super().record_step(*_args)
        base = getattr(self, 'resume_start', None)
        if base is not None and self.successful_updates <= base + 3 and dist_utils.is_main_process():
            raw = dist_utils.de_parallel(self.model)
            row = dict(successful_updates=self.successful_updates, resumed_updates=self.successful_updates-base,
                       c_projection_grad_norm=single.gradient_norm(raw.frontend.projection.parameters()),
                       learning_rates=[g['lr'] for g in self.optimizer.param_groups],
                       g5_forwards=self.active_diagnostic.report()['forwards'])
            write_json(self.output_dir / 'resume_updates.json', row)
            print('resume_update', row, flush=True)
        if self.successful_updates <= 3 and dist_utils.is_main_process():
            path = self.output_dir / 'startup_updates.json'
            row = json.loads(path.read_text())
            raw=dist_utils.de_parallel(self.model)
            row.update(cache_mode='shared_evidence', checkpoint_encoding=True,
                c_policy='W1_level_from_first_batch',c_projection_lr=5e-5,
                c_projection_grad_norm=single.gradient_norm(raw.frontend.projection.parameters()),
                **WIDE_SETTINGS,
                g5_counts=validate_cache_counts(self.active_diagnostic.report()),
                frozen_unused_encoder_parameters=249920)
            write_json(path, row)

    def evaluate_components(self,epoch,mode):
        results={}
        for name,model in (('raw',dist_utils.de_parallel(self.model)),('ema',self.ema.module)):
            with evaluation_parameters(model),ExitStack() as stack:
                stack.enter_context(LevelContext(model,self.c_selector,self.c_weight))
                if mode in ('full','scene'):
                    stack.enter_context(query_prior(model,self.c_weight))
                    stack.enter_context(claim_rank(model))
                if mode=='scene':
                    stack.enter_context(scene_confidence(model,self.postprocessor,'native'))
                diag=stack.enter_context(wide_training_context(model))
                metrics,ev=evaluate(model,self.criterion,self.postprocessor,self.val_dataloader,
                    self.evaluator,self.device,epoch,use_wandb=False)
                validate_cache_counts(diag.report())
                coco=ev.coco_eval['bbox']
                small=coco.eval['precision'][5,:,:,coco.params.areaRngLbl.index('small'),-1]
                metrics['small75']=float(small[small>=0].mean())
                vals=metrics['coco_eval_bbox']
                if len(set(coco.params.imgIds))!=548 or len(vals)!=12 or not all(map(math.isfinite,[*vals,metrics['small75']])):
                    raise RuntimeError('Incomplete validation')
                results[name]=metrics
        return results

    def save_checkpoints(self, record, improved):
        rank_rng = dist_utils.all_gather(capture_rank_rng(self))
        if dist_utils.is_main_process():
            state = self.state_dict()
            state.update(record, initialization=self.provenance, training_protocol=POLICY,
                **WIDE_SETTINGS,
                cache_mode='shared_evidence', checkpoint_encoding=True, rank_rng=rank_rng,
                rng_resume_note='Rank and loader-generator state saved; worker internal state is not serialized.')
            for filename in [f'epoch_{self.last_epoch + 1:03d}.pth', 'last.pth',
                             *[f'best_{name}.pth' for name, better in improved.items() if better]]:
                torch.save(state, self.output_dir / filename)

    def run_epochs(self, progress):
        best = dict(progress['best_ap'])
        updates = progress['optimizer_updates']
        skips = progress['skipped_updates']
        attempted = progress['attempted_updates']
        started = time.monotonic()
        for epoch in range(self.last_epoch+1, self.cfg.epochs):
            if self.last_epoch != epoch - 1:
                raise RuntimeError('Training epoch lost continuity')
            self.train_dataloader.set_epoch(epoch)
            self.train_dataloader.sampler.set_epoch(epoch)
            start_lrs = [group['lr'] for group in self.optimizer.param_groups]
            raw = dist_utils.de_parallel(self.model)
            with (wide_training_context(raw) as diagnostic,
                  DirectSelection(raw, self.c_selector, self.c_weight) as selection,
                  Guard(raw, selection, epoch, self.output_dir) as guard):
                self.active_diagnostic = diagnostic
                stats = train_one_epoch(self.model, self.criterion, self.train_dataloader, self.optimizer,
                    self.device, epoch, epochs=self.cfg.epochs, use_wandb=False,
                    max_norm=self.cfg.clip_max_norm, print_freq=self.cfg.print_freq,
                    ema=self.ema, scaler=self.scaler, lr_warmup_scheduler=self.lr_warmup_scheduler,
                    writer=self.writer, output_dir=self.output_dir, log_optimizer_updates=True,grad_clip_fn=clip_detector)
                counts = validate_cache_counts(diagnostic.report())
                if counts['forwards'] != selection.calls + guard.retries:
                    raise RuntimeError('Unexpected number of detector forwards')
            self.active_diagnostic = None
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
            if selection.calls != len(self.train_dataloader) or not selection.count:
                raise RuntimeError('Missing level C handoff')
            state = capture_rank_rng(self)
            applied=dist_utils.all_gather((selection.calls,selection.members))
            assert len(applied)==8 and all(n==404 for n,_ in applied)
            level=self.evaluate_components(epoch,'admit')
            full=self.evaluate_components(epoch,'full')
            metrics=self.evaluate_components(epoch,'scene')
            restore_rng(self, state, dist_utils.get_rank())
            improved = {name: metrics[name]['coco_eval_bbox'][0] > best[name] for name in best}
            for name in best:
                best[name] = max(best[name], metrics[name]['coco_eval_bbox'][0])
            record = dict(checkpoint_role=POLICY['method'], epoch=epoch, completed_epochs=epoch + 1,
                **WIDE_SETTINGS,
                data_epoch=epoch, native_last_epoch=self.last_epoch, metrics=metrics['ema'],
                raw_metrics=metrics['raw'], best_ap=dict(best), optimizer_updates=updates,
                level_only={k:v['coco_eval_bbox'] for k,v in level.items()},full=full,
                applied_images=sum(n*2 for n,_ in applied),changed_members=sum(count for _,count in applied),
                level_small75={k:v['small75'] for k,v in level.items()}, fp32_retries=guard.retries,
                c_projection_joint=True,scene_enabled=True,
                c_calls=selection.calls, c_changed_slots_local=selection.count,
                skipped_updates=skips, attempted_updates=attempted, ema_updates=self.ema.updates,
                learning_rates=[group['lr'] for group in self.optimizer.param_groups],
                training_start_learning_rates=start_lrs, training_end_learning_rates=end_lrs,
                cache_mode='shared_evidence', g5_counts=counts, stage2_rollback=False, train=stats,
                elapsed_seconds=progress['elapsed_seconds'] + time.monotonic() - started)
            self.save_checkpoints(record, improved)
            if dist_utils.is_main_process():
                with (self.output_dir / 'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record, allow_nan=False) + '\n')
                write_json(self.output_dir / 'status.json', dict(record,
                    status='completed' if epoch == self.cfg.epochs - 1 else 'training'))
            torch.distributed.barrier()


def preflight(args):
    """Three real AMP/DDP updates; this process never enters the real training loop."""
    dist_utils.setup_distributed(seed=0)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    failed = False
    handles = []
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Preflight requires eight GPU ranks')
        cfg, _model, provenance = build_fresh_model(args.config, args.initialization)
        cfg.output_dir, cfg.summary_dir, cfg.device = str(output / 'probe_runtime'), str(output / 'probe_runtime/summary'), 'cuda'
        solver = WideEvidenceFull120Solver(cfg)
        solver.train()
        solver.preflight_observe_content = True
        raw, ema = dist_utils.de_parallel(solver.model), solver.ema.module
        head = raw.boundary_content.head
        sampler = raw.first_sampling_head.projection.weight
        projection = raw.refiner.heads[0].projection.weight
        initial_sampler, initial_projection = sampler.detach().clone(), projection.detach().clone()
        initial_outputs = [layer.weight.detach().clone() for layer in head.content_out]
        if (ema.boundary_content.head is head
                or next(ema.boundary_content.head.parameters()).data_ptr() == next(head.parameters()).data_ptr()
                or ema.refiner.heads[0].projection.weight.data_ptr() == projection.data_ptr()):
            raise RuntimeError('Raw and EMA must own independent content and G5 heads')
        solver.train_dataloader.set_epoch(0)
        solver.train_dataloader.sampler.set_epoch(0)
        iterator = iter(solver.train_dataloader)

        def batch(resolution):
            images, targets = next(iterator)
            images = F.interpolate(images.to(solver.device), size=(resolution, resolution),
                                   mode='bilinear', align_corners=False)
            targets = [{key: value.to(solver.device) if isinstance(value, torch.Tensor) else value
                        for key, value in target.items()} for target in targets]
            return images, targets

        images, targets = batch(PREFLIGHT_RESOLUTIONS[0])
        eval_images = F.interpolate(images, size=(640, 640), mode='bilinear', align_corners=False)
        raw.eval()
        ema.eval()
        # EMA parameters are frozen. Match the real evaluate_components path:
        # even under no_grad, trainable raw parameters can choose a numerically
        # different inference kernel (observed FP32 logit delta 9.54e-7 on CPU).
        with (evaluation_parameters(raw), torch.no_grad(),
              LevelContext(raw, solver.c_selector, solver.c_weight),
              LevelContext(ema, solver.c_selector, solver.c_weight)):
            with G5CacheDiagnostic(raw, 'baseline', checkpoint_encoding=True):
                baseline = raw(eval_images)
            with wide_training_context(raw) as diagnostic:
                on = raw(eval_images)
                raw.boundary_content.enabled = False
                if not ema.boundary_content.enabled:
                    raise RuntimeError('Raw enable flag leaked into EMA')
                off = raw(eval_images)
                raw.boundary_content.enabled = True
                validate_cache_counts(diagnostic.report())
            with wide_training_context(ema) as diagnostic:
                ema_outputs = ema(eval_images)
                validate_cache_counts(diagnostic.report())
            identity = initial_prediction_comparisons(baseline, on, off, ema_outputs)
            write_json(output / f'preflight_initial_predictions_rank{dist_utils.get_rank()}.json',
                dict(comparisons=identity, raw_ema_parameter_inference_mode_matched=True,
                     required_comparison='exact'))
            mismatches = [f'{pair}.{key}' for pair, values in identity.items()
                          for key, value in values.items() if not value['exact']]
            if mismatches:
                raise RuntimeError(f'Initial prediction identity failed for {mismatches}: {identity}')
        del baseline, on, off, ema_outputs, eval_images

        observed = {}
        def count_c(*_args):
            observed['c_calls'] += 1
        def capture_late(_module, inputs):
            observed['late_score_input'] = inputs[0]
        def verify_dn(_module, inputs, result):
            distribution = inputs[5]
            dn = distribution['num_denoising']
            if not torch.equal(result[:, :dn], distribution['pred_corners'][:, :dn]):
                raise RuntimeError('Shared G5 changed the native DN prefix')
            observed['g5_dn_checks'] += 1
        handles.extend((raw.frontend.register_forward_hook(count_c),
            raw.refiner.heads[-1].score_head.register_forward_pre_hook(capture_late),
            raw.refiner.register_forward_hook(verify_dn)))
        records = []
        solver.model.train()
        solver.criterion.train()
        for step, resolution in enumerate(PREFLIGHT_RESOLUTIONS):
            if step:
                images, targets = batch(resolution)
            observed.clear()
            observed.update(c_calls=0, g5_dn_checks=0)
            solver.optimizer.zero_grad(set_to_none=True)
            probe=Probe()
            with (wide_training_context(raw) as diagnostic,
                  DirectSelection(raw,solver.c_selector,solver.c_weight) as selection,
                  raw.frontend.boundary_encoder.register_forward_pre_hook(probe.branch),
                  raw.frontend.register_forward_hook(probe.handoff)):
                solver.active_diagnostic = diagnostic
                with torch.autocast(device_type='cuda'):
                    predictions = solver.model(images, targets=targets)
                counts = validate_cache_counts(diagnostic.report())
                content_stats = single.content_diagnostics(raw)
                if (observed['c_calls'] != 1 or observed['g5_dn_checks'] != 6
                        or not all(content_stats.get(key) for key in ('dn_exact', 'evidence_live', 'content_live'))):
                    raise RuntimeError('Expected C once, six unchanged DN prefixes, live content and evidence')
                # The last readout's actual evidence input must depend on the first
                # encoder even before zero-initialized score heads become trainable.
                cross_layer = torch.autograd.grad(observed.pop('late_score_input').float().square().mean(),
                    projection, retain_graph=True)[0]
                cross_norm = float(cross_layer.float().norm())
                if not math.isfinite(cross_norm) or cross_norm <= 0:
                    raise RuntimeError('Last G5 readout lost its live path to the first encoder')
                del cross_layer
                with torch.autocast(device_type='cuda', enabled=False):
                    losses = solver.criterion(predictions, targets, epoch=0, step=step,
                        global_step=step, epoch_step=404)
                localization_norm = solver.preflight_content_localization_norm
                solver.scaler.scale(sum(losses.values())).backward()
                expected = solver.sampling_route.last_target.clone()
                torch.distributed.all_reduce(expected)
                expected /= dist_utils.get_world_size()
                torch.testing.assert_close(sampler.grad, expected, atol=1e-7, rtol=1e-5)
                for parameter in (head.content_out[0].weight, projection):
                    expected = parameter.grad.clone()
                    torch.distributed.all_reduce(expected)
                    expected /= dist_utils.get_world_size()
                    torch.testing.assert_close(parameter.grad, expected, atol=1e-7, rtol=1e-5)
                solver.scaler.unscale_(solver.optimizer)
                families = {prefix: single.gradient_norm(parameter for name, parameter in raw.named_parameters()
                    if name.startswith(prefix)) for prefix in ('backbone.', 'encoder.', 'decoder.', 'frontend.', 'refiner.')}
                if any(value <= 0 for value in families.values()):
                    raise RuntimeError('A required detector family received no gradient')
                encoder_norms = {name: single.gradient_norm(getattr(raw.refiner.heads[0], name).parameters())
                                 for name in ENCODER_PARTS}
                for later_head in raw.refiner.heads[1:]:
                    for name in ENCODER_PARTS:
                        if any(parameter.grad is not None for parameter in getattr(later_head, name).parameters()):
                            raise RuntimeError('A frozen later encoder received gradients')
                head_norm = single.gradient_norm(head.parameters())
                if head_norm <= 0:
                    raise RuntimeError('Content reconstruction received no gradient')
                sampler_norm = single.gradient_norm([sampler])
                condition_norm = single.gradient_norm(list(head.query_condition.parameters())
                    + list(head.evidence_condition.parameters()) + list(head.gates.parameters()))
                projection_norm=single.gradient_norm(raw.frontend.projection.parameters())
                clip_detector(solver.optimizer,.1)
                before = solver.successful_updates
                solver.scaler.step(solver.optimizer)
                solver.scaler.update()
                if solver.successful_updates != before + 1:
                    raise RuntimeError('Preflight optimizer update was skipped')
                solver.ema.update(solver.model)
                solver.lr_warmup_scheduler.step()
                counts = validate_cache_counts(diagnostic.report())
                if counts['wide_band']['encode_calls'] <= counts['forwards']:
                    raise RuntimeError('Expected wide evidence checkpoint recomputation during backward')
            solver.active_diagnostic = None
            if selection.calls != 1:
                raise RuntimeError('Expected one C selection per training forward')
            records.append(dict(step=step + 1, g5_counts=counts, c_calls=1, g5_dn_exact_layers=6,
                c_changed_slots=selection.count,c_members=selection.members,c_paths_scaled=probe.norms.copy(),
                c_projection_grad_norm=projection_norm,
                input_image_size=list(images.shape[-2:]),
                encoding_image_size=counts['wide_band']['last_encoding_image_size'],
                later_readout_to_first_encoder_gradient_norm=cross_norm,
                first_encoder_full_loss_gradient_norms=encoder_norms, detector_gradient_norms=families,
                sampler_localization_gradient_norm=sampler_norm, content_gradient_norm=head_norm,
                content_condition_gradient_norm=condition_norm,
                content_final_localization_gradient_norm=localization_norm, content_forward=content_stats,
                synchronized_sampler_gradient_matches=True, synchronized_content_g5_gradients_match=True))
            del predictions, losses, images, targets
        for key in ('pool','q'):
            if not any(row['c_paths_scaled'].get(key,0)>0 for row in records[1:]):
                raise RuntimeError(f'Missing joint C projection path {key}')
        if not any(row['c_projection_grad_norm']>0 for row in records[1:]):
            raise RuntimeError('Missing C projection gradient')
        sampler_change = float((sampler.detach() - initial_sampler).abs().max())
        projection_change = float((projection.detach() - initial_projection).abs().max())
        content_change = max(float((layer.weight.detach() - initial).abs().max())
                             for layer, initial in zip(head.content_out, initial_outputs))
        if (min(sampler_change, projection_change, content_change) <= 0
                or not any(all(value > 0 for value in row['first_encoder_full_loss_gradient_norms'].values())
                           and row['content_condition_gradient_norm'] > 0
                           and row['content_final_localization_gradient_norm'] > 0
                           and row['sampler_localization_gradient_norm'] > 0 for row in records[1:])):
            raise RuntimeError('Expected actual updates and live encoder/content/sampler training after zero init')
        if (G5CacheDiagnostic._owner is not None or WideBandEvidence._owner is not None
                or 'forward' in vars(raw) or 'forward' in vars(ema)):
            raise RuntimeError('A temporary G5 closure leaked beyond its context')
        report = dict(passed=True, rank=dist_utils.get_rank(), steps=records,
            **WIDE_SETTINGS,
            initial_prediction_comparisons=identity, initial_comparisons_required='exact',
            raw_ema_parameter_inference_mode_matched=True, ema_independent=True,
            sampler_max_abs_change=sampler_change, first_g5_projection_max_abs_change=projection_change,
            content_output_max_abs_change=content_change, transient_state_discarded=True,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            initialization=provenance, batch_per_gpu=2, resolutions=list(PREFLIGHT_RESOLUTIONS))
        write_json(output / f'preflight_rank{dist_utils.get_rank()}.json', report)
        ranks = dist_utils.all_gather(report)
        if dist_utils.is_main_process():
            write_json(output / 'preflight.json', dict(passed=True, wide_evidence_passed=True,
                       ranks=ranks, protocol=POLICY))
            print(json.dumps(dict(phase='preflight', passed=True, rank_count=len(ranks))), flush=True)
    except BaseException as error:
        failed = True
        write_json(output / f'preflight_failure_rank{dist_utils.get_rank()}.json', dict(error=repr(error)))
        raise
    finally:
        for handle in handles:
            handle.remove()
        single.cleanup(failed)


def validate_preflight_report(report):
    if (not report.get('passed') or not report.get('wide_evidence_passed')
            or report.get('protocol', {}).get('method') != POLICY['method']
            or any(report.get('protocol', {}).get(key) != value for key, value in WIDE_SETTINGS.items())
            or len(report.get('ranks', [])) != 8 or not all(row['passed'] for row in report['ranks'])):
        raise RuntimeError('Three-step wide-evidence preflight must pass on all eight ranks')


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
    report = json.loads((output.parent / 'preflight.json').read_text())
    validate_preflight_report(report)
    dist_utils.setup_distributed(seed=0)
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Expected one complete eight-GPU node')
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            write_json(output / 'status.json', dict(status='initializing', completed_epochs=0, **WIDE_SETTINGS))
        torch.distributed.barrier()
        cfg, _model, provenance = build_fresh_model(args.config, args.initialization)
        for key, value in dict(output_dir=str(output), summary_dir=str(output / 'summary'), device='cuda', seed=0).items():
            setattr(cfg, key, value)
            cfg.yaml_cfg[key] = value
        solver = WideEvidenceFull120Solver(cfg)
        solver.provenance = provenance
        solver.train()
        if dist_utils.is_main_process():
            (output / 'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
            write_json(output / 'provenance.json', dict(provenance, world_size=8,
                total_batch_size=16, validation_total_batch_size=32,
                native_fit_used=False, stage2_rollback=False, preflight_state_discarded=True))
        raise RuntimeError('Use tools/resume_c_joint.py with epoch_060.pth')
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
