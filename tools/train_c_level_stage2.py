"""Train level-aware C for the entire fixed-resolution stage, and track two evaluation rules."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time
import traceback
import os
import random
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import train_g5_wide_evidence_full120 as wide
from tools.c_level_selection import LevelSelection, _take
from tools.c_claim_rank import claim_rank, load_claim_rank
from tools.c_level_query_prior import admission_pool, load_query_prior, query_prior
from src.misc import dist_utils


def regather(out, raw, selected):
    pool = out['pool']
    evidence = _take(raw, selected).reshape_as(pool['selected_boundary_evidence'])
    return dict(
        out,
        content=_take(pool['memory'], selected).detach(),
        boxes_unact=_take(pool['coarse_unact'], selected).detach(),
        pool=dict(pool, selected_local=selected, selected_boundary_evidence=evidence),
    )


class LevelContext:
    """Discrete FP32 choice, then separately gather the live Q evidence."""

    def __init__(self, model, selector, admission_weight=None):
        self.front = model.frontend
        self.selector = selector
        self.admission_weight = admission_weight
        self.raw = None
        self.count = 0
        self.calls = 0

    def capture(self, module, args):
        self.raw = args[0]

    def choose(self, module, args, out):
        pool = out['pool']
        h, w = args[3].shape[-2:]
        if h != w or h % 4 or args[1].shape[1] != h*h + (h//2)**2 + (h//4)**2:
            raise RuntimeError('Expected aligned stride 8/16/32 feature maps')
        with torch.no_grad(), torch.autocast('cuda', enabled=False):
            p = {
                k: pool[k].detach().float()
                for k in ('boxes', 'base_logits', 'logits', 'selected_boundary_evidence')
            }
            p.update(ids=pool['ids'], selected_local=pool['selected_local'], image_size=h*8)
            if self.admission_weight is not None:
                p = admission_pool(p, self.raw.detach().float(), self.admission_weight)
            selected = self.selector(p)
        updated = regather(out, self.raw, selected)
        self.raw = None
        self.calls += 1
        self.count += int((pool['selected_local'] != selected).sum())
        if torch.is_grad_enabled() and not updated['pool']['selected_boundary_evidence'].requires_grad:
            raise RuntimeError('Detached Q evidence')
        return updated

    def __enter__(self):
        self.handles = [
            self.front.boundary_encoder.register_forward_pre_hook(self.capture),
            self.front.register_forward_hook(self.choose, prepend=True),
        ]
        return self

    def __exit__(self, *args):
        for h in self.handles:
            h.remove()
        self.raw = None


def restore_rng(solver, state, rank):
    if state['rank'] != rank:
        raise ValueError('Unexpected saved rank')
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda'] is not None:
        torch.cuda.set_rng_state(state['torch_cuda'], solver.device)
    solver.train_dataloader.generator.set_state(state['train_loader_generator'])
    solver.val_dataloader.generator.set_state(state['val_loader_generator'])


def validate_progress(completed, attempts, updates, skips, scheduler_epoch, ema_updates):
    if not (attempts == 404 * completed == updates + skips == ema_updates and scheduler_epoch == completed):
        raise ValueError('Optimizer, EMA or scheduler counts lost continuity')


def restore(args, output, rank):
    cfg, _, provenance = wide.build_fresh_model(args.config, args.initialization)
    for key, v in dict(
        output_dir=str(output), summary_dir=str(output / 'summary'), device='cuda', seed=0
    ).items():
        setattr(cfg, key, v)
        cfg.yaml_cfg[key] = v
    solver = wide.WideEvidenceFull120Solver(cfg)
    solver.train()
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    start = state['completed_epochs']
    if (
        start != args.start
        or state['epoch'] != start - 1
        or state['last_epoch'] != start - 1
        or len(state['rank_rng']) != 8
        or state['cache_mode'] != 'shared_evidence'
        or state['evidence_mode'] != 'wide_band'
        or solver.criterion.weight_dict.get('loss_ddf', 0.0)
    ):
        raise ValueError('Expected original stage-2 training state')
    solver.load_state_dict(state)
    solver.provenance = dict(provenance, continuation=str(args.checkpoint), start=start, arm=args.arm)
    solver.successful_updates = state['optimizer_updates']
    validate_progress(
        start,
        state['attempted_updates'],
        solver.successful_updates,
        state['skipped_updates'],
        solver.lr_scheduler.last_epoch,
        solver.ema.updates,
    )
    if (
        solver.last_epoch + 1 != start
        or not solver.optimizer.state
        or [g['lr'] for g in solver.optimizer.param_groups] != state['learning_rates']
        or solver.scaler.get_scale() != state['scaler']['scale']
        or solver.lr_warmup_scheduler.last_step != state['lr_warmup_scheduler']['last_step']
    ):
        raise RuntimeError('Missing continuation state')
    return solver, state['rank_rng'][rank], state['skipped_updates'], state['metrics']['coco_eval_bbox']


def measure(solver, selector, level, admission_weight=None):
    with ExitStack() as stack:
        if level:
            for model in [dist_utils.de_parallel(solver.model), solver.ema.module]:
                stack.enter_context(LevelContext(model, selector, admission_weight))
        values = solver.evaluate_components(solver.last_epoch)
    return {k: v['coco_eval_bbox'] for k, v in values.items()}


def update_best(best, metrics):
    improved = {key: metrics[key][0] > best[key] for key in best}
    for key in best:
        best[key] = max(best[key], metrics[key][0])
    return improved


def checkpoint_stats(solver, completed, skips):
    validate_progress(
        completed,
        completed * 404,
        solver.successful_updates,
        skips,
        solver.lr_scheduler.last_epoch,
        solver.ema.updates,
    )
    if solver.sampling_route.replacements != (completed - 72) * 404:
        raise ValueError('Missing first-layer final-localization gradient')


def with_prior(solver, selector, weight, admission_weight=None, extra_rank=False):
    with ExitStack() as stack:
        for model in (dist_utils.de_parallel(solver.model), solver.ema.module):
            stack.enter_context(LevelContext(model, selector, admission_weight))
            stack.enter_context(query_prior(model, weight))
            if extra_rank:
                stack.enter_context(claim_rank(model))
        return solver.evaluate_components(solver.last_epoch)


def run(args):
    dist_utils.setup_distributed(seed=0)
    rank = dist_utils.get_rank()
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected exactly eight training ranks')
    output = args.output
    if rank == 0:
        output.mkdir(exist_ok=False)
    torch.distributed.barrier()
    weight = load_query_prior('cuda', source='W1' if args.w1_admission else 'E86')
    admission_weight = weight if args.w1_admission else None
    policy = dict(
        wide.POLICY,
        method='level_c_stage2_with_query_prior',
        resumed_after_epoch=72,
        pretrained_detector_loaded=True,
        continuation_epochs=48,
        stage2_rollback=False,
        selection='level_25052',
        risk='static_25047',
        training_prior=False,
        evaluation_prior='native_25075',
        prior_weights=weight.tolist(),
        checkpoint_selection='full validation AP with level and query prior',
        control='level without query prior on the same weights',
    )
    if args.w1_admission:
        args.arm = 'W1'
        policy.update(method='w1_admission_stage2', selection='w1_25122_then_level_25052',
                      training_prior='admission_only_25122', evaluation_prior='shared_w1_25122',
                      control='W1 admission without final query prior on the same weights')
    if args.claim_rank:
        if not args.w1_admission:
            raise ValueError('The conditional readout was fitted on W1 admission and ranking')
        policy.update(method='w1_admission_stage2_with_class_competition',
                      extra_readout='evaluation only, after W1 six-term prior, per class',
                      claim_weights=load_claim_rank('cpu').tolist(),
                      control='same W1 selection with and without six-term prior before competition',
                      checkpoint_selection='full AP after W1 prior and conditional per-class competition')
    wide.POLICY = policy
    solver, rng, skips, reference = restore(args, output, rank)
    solver.provenance.update(
        training_protocol=policy,
        detector_checkpoint=str(args.checkpoint),
        training_start_completed_epochs=72,
        original_seed_initialization=str(args.initialization),
    )
    selector = LevelSelection.load('level').to(solver.device)
    raw = dist_utils.de_parallel(solver.model)
    if (
        solver.train_dataloader.collate_fn.stop_epoch != 72
        or solver.cfg.epochs != 120
        or raw.frontend.num_queries != 300
        or raw.frontend.pool_size != 1200
        or not raw.first_sampling_enabled
        or not raw.boundary_content.enabled
        or len(raw.refiner.heads) != 6
        or skips != 9
    ):
        raise RuntimeError('Invalid second-stage configuration')
    if rank == 0:
        (output / 'effective_config.yml').write_text(yaml.safe_dump(solver.cfg.yaml_cfg, sort_keys=False))
        wide.write_json(output / 'provenance.json', solver.provenance)
        wide.write_json(output / 'status.json', dict(status='checking_initial_ema', completed_epochs=72))
    baseline = measure(solver, selector, False)
    if baseline['ema'] != reference:
        raise RuntimeError('Original 72-epoch EMA did not reproduce all twelve metrics')
    restore_rng(solver, rng, rank)
    if rank == 0:
        wide.write_json(
            output / 'initial.json',
            dict(
                native=baseline,
                exact=True,
                restored_after=72,
                optimizer_updates=solver.successful_updates,
                ema_updates=solver.ema.updates,
                skipped_updates=skips,
                policy=policy,
            ),
        )
        wide.write_json(output / 'status.json', dict(status='training', completed_epochs=72, data_epoch=72))
    best = dict(raw=-1.0, ema=-1.0)
    started = time.monotonic()
    for epoch in range(72, 120):
        if solver.last_epoch != epoch - 1:
            raise ValueError('Non-contiguous continuation')
        loader = solver.train_dataloader
        loader.set_epoch(epoch)
        loader.sampler.set_epoch(epoch)
        before = solver.successful_updates
        lrs = [g['lr'] for g in solver.optimizer.param_groups]
        with wide.wide_training_context(raw) as diagnostic, LevelContext(raw, selector, admission_weight) as selection:
            solver.active_diagnostic = diagnostic
            stats = wide.train_one_epoch(
                solver.model,
                solver.criterion,
                loader,
                solver.optimizer,
                solver.device,
                epoch,
                epochs=120,
                use_wandb=False,
                max_norm=solver.cfg.clip_max_norm,
                print_freq=100,
                ema=solver.ema,
                scaler=solver.scaler,
                lr_warmup_scheduler=solver.lr_warmup_scheduler,
                writer=solver.writer,
                output_dir=output,
                log_optimizer_updates=True,
            )
            counts = wide.validate_cache_counts(diagnostic.report())
        solver.active_diagnostic = None
        updates, skipped = int(stats['optimizer_updates']), int(stats['optimizer_skipped_steps'])
        if (
            selection.calls != 404
            or not selection.count
            or updates + skipped != 404
            or solver.successful_updates - before != updates
        ):
            raise RuntimeError('Unexpected training calls or optimizer accounting')
        swaps = sum(dist_utils.all_gather(selection.count))
        end_lrs = [g['lr'] for g in solver.optimizer.param_groups]
        skips += skipped
        wide.advance_epoch_scheduler(solver.lr_scheduler, solver.lr_warmup_scheduler)
        solver.last_epoch = epoch
        checkpoint_stats(solver, epoch + 1, skips)
        # Keep validation from advancing the next training batch's random state.
        state = wide.capture_rank_rng(solver)
        level = measure(solver, selector, True, admission_weight)
        base = with_prior(solver, selector, weight, admission_weight)
        full = with_prior(solver, selector, weight, admission_weight, extra_rank=True) if args.claim_rank else base
        restore_rng(solver, state, rank)
        improved = update_best(best, {k: v['coco_eval_bbox'] for k, v in full.items()})
        record = dict(
            checkpoint_role=policy['method'],
            epoch=epoch,
            completed_epochs=epoch + 1,
            data_epoch=epoch,
            native_last_epoch=epoch,
            metrics=full['ema'],
            raw_metrics=full['raw'],
            level_only=level,
            prior_only={k: v['coco_eval_bbox'] for k, v in base.items()},
            best_ap=dict(best),
            optimizer_updates=solver.successful_updates,
            skipped_updates=skips,
            attempted_updates=(epoch + 1) * 404,
            ema_updates=solver.ema.updates,
            training_start_learning_rates=lrs,
            training_end_learning_rates=end_lrs,
            learning_rates=[g['lr'] for g in solver.optimizer.param_groups],
            g5_counts=counts,
            stage2_rollback=False,
            train=stats,
            epoch_replacements=swaps,
            elapsed_seconds=time.monotonic() - started,
        )
        solver.save_checkpoints(record, improved)
        if rank == 0:
            with (output / 'metrics.jsonl').open('a') as stream:
                stream.write(
                    json.dumps(
                        dict(record, **wide.WIDE_SETTINGS, cache_mode='shared_evidence'), allow_nan=False
                    )
                    + '\n'
                )
            wide.write_json(
                output / 'status.json', dict(record, status='completed' if epoch == 119 else 'training')
            )
            print(
                'completed',
                epoch + 1,
                'ema',
                full['ema']['coco_eval_bbox'][:4],
                'level only',
                level['ema'][:4],
                flush=True,
            )
        torch.distributed.barrier()
    dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('config', 'checkpoint', 'initialization', 'output'):
        parser.add_argument('--' + field, type=Path, required=True)
    parser.add_argument('--w1-admission', action='store_true', help='Use W1 prior for admission and final ranking')
    parser.add_argument('--claim-rank', action='store_true', help='Report conditional class competition after W1')
    parser.set_defaults(start=72, arm='L')
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        traceback.print_exc()
        sys.stderr.flush()
        if int(os.environ.get('RANK', '0')) == 0 and args.output.is_dir():
            wide.write_json(args.output / 'failure.json', dict(error=repr(exc)))
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
