#!/usr/bin/env python3
"""Conditional fresh 120-epoch C supervision experiment; never submits a job.

Reuse the complete wide G5 + C + Q runner and its backbone-only initialization.
Only training's encoder-pool VFL changes: native VFL plus corrected C VFL with
live boundary evidence and detached native logits/classification-head weights.
"""
from contextlib import contextmanager, ExitStack
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from tools import train_g5_wide_evidence_full120 as base
from tools.c_decoupled_score import CDecoupledScoreContext

POLICY = dict(base.POLICY,
    method='c_decoupled_boundary_live_wide_scratch120',
    detector_supervision='original_losses_except_encoder_pool_vfl_native_plus_isolated_C',
    c_supervision_only=True, c_new_parameters=0, c_decoupled_weight=1.,
    c_boundary_evidence_detached=False, c_native_logits_detached_in_isolated=True,
    c_classifier_weight_detached_in_isolated=True,
    c_matching='original_encoder_pool_matching_boxes_and_normalizer',
    c_context_scope='training_only_after_raw_and_EMA_construction',
    inference_structure_unchanged=True)
VFL_KEYS = ('base_vfl', 'corrected_vfl', 'isolated_vfl', 'mixed_vfl')


class _LossObserver:
    def __init__(self, context, verify_gradients):
        self.context, self.verify_gradients = context, verify_gradients
        self.calls = 0
        self.sums = dict.fromkeys(VFL_KEYS, 0.)
        self.gradient_checks = []

    def observe(self, _module, _inputs, _output):
        context, stats = self.context, self.context.last_stats
        if (stats.get('encoder_calls') != 1 or stats.get('evidence_detached') is not False
                or not stats.get('isolated_base_logits_detached')
                or not stats.get('isolated_classifier_weight_detached')):
            raise RuntimeError('Unexpected C supervision route')
        self.calls += 1
        for key in VFL_KEYS:
            self.sums[key] += stats[key]
        if self.verify_gradients:
            raw = context.model
            delta = raw.frontend.delta_projection.weight
            boundary = raw.frontend.projection.weight
            score = raw.decoder.enc_score_head.weight
            isolated = torch.autograd.grad(context.last_isolated, (delta, boundary, score),
                retain_graph=True, allow_unused=True)
            native = torch.autograd.grad(context.last_native, (delta, score),
                retain_graph=True, allow_unused=True)
            if isolated[0] is None or isolated[1] is None or isolated[2] is not None or native[0] is not None:
                raise RuntimeError('C isolated/native gradients violated their declared routes')
            gradients = (isolated[0], isolated[1], native[1])
            if any(gradient is None or not bool(torch.isfinite(gradient).all()) for gradient in gradients):
                raise RuntimeError('Missing or nonfinite C supervision gradients')
            norms = [float(gradient.detach().float().norm()) for gradient in gradients]
            self.gradient_checks.append(dict(isolated_delta_projection_norm=norms[0],
                isolated_boundary_projection_norm=norms[1], native_classifier_norm=norms[2],
                isolated_classifier_unused=True, native_C_unused=True))
        # Diagnostic graphs are unnecessary after observing this criterion call.
        context.last_native = context.last_isolated = context.last_original_corrected = None

    def report(self, expected_calls):
        context = self.context
        if not self.calls == context.criterion_calls == context.encoder_calls == expected_calls:
            raise RuntimeError('C supervision did not cover every training criterion call')
        result = dict(criterion_calls=self.calls, encoder_calls=context.encoder_calls,
            **{f'mean_{key}': value / self.calls for key, value in self.sums.items()},
            evidence_detached=False, base_logits_detached=True, classifier_weight_detached=True)
        if not all(math.isfinite(result[f'mean_{key}']) for key in VFL_KEYS):
            raise RuntimeError('Nonfinite epoch C statistics')
        if self.verify_gradients:
            result['gradient_checks'] = list(self.gradient_checks)
            for key in ('isolated_delta_projection_norm', 'isolated_boundary_projection_norm',
                        'native_classifier_norm'):
                if not any(row[key] > 0 for row in self.gradient_checks):
                    raise RuntimeError(f'No nonzero preflight gradient: {key}')
        return result


@contextmanager
def training_supervision(model, criterion, verify_gradients=False):
    raw = dist_utils.de_parallel(model)
    with CDecoupledScoreContext(raw, criterion, weight=1., detach_evidence=False) as context:
        observer = _LossObserver(context, verify_gradients)
        handle = criterion.register_forward_hook(observer.observe)
        try:
            yield observer
        finally:
            handle.remove()
            context.last_native = context.last_isolated = context.last_original_corrected = None


def _validate_c_preflight(report):
    ranks = report.get('ranks', [])
    if not report.get('c_decoupled_passed') or len(ranks) != 8:
        raise RuntimeError('All eight C decoupling preflight ranks must pass')
    for row in ranks:
        stats = row.get('c_decoupled', {})
        if (stats.get('criterion_calls') != 3 or stats.get('encoder_calls') != 3
                or len(stats.get('gradient_checks', [])) != 3
                or stats.get('evidence_detached') is not False
                or not stats.get('base_logits_detached') or not stats.get('classifier_weight_detached')):
            raise RuntimeError('Missing three-step C supervision validation')


@contextmanager
def runner_patches():
    original_epoch, original_preflight = base.train_one_epoch, base.preflight
    original_validate, original_policy = base.validate_preflight_report, base.POLICY

    def train_one_epoch(model, criterion, loader, optimizer, device, epoch, **kwargs):
        with training_supervision(model, criterion) as observer:
            stats = original_epoch(model, criterion, loader, optimizer, device, epoch, **kwargs)
            c_stats = observer.report(expected_calls=len(loader))
        # The context is gone before any raw/EMA evaluation or checkpoint saving.
        world_size = dist_utils.get_world_size()
        if world_size > 1:
            means = torch.tensor([c_stats[f'mean_{key}'] for key in VFL_KEYS],
                                 dtype=torch.float64, device=device)
            torch.distributed.all_reduce(means)
            for key, value in zip(VFL_KEYS, (means / world_size).tolist()):
                c_stats[f'mean_{key}'] = value
        c_stats.update(world_size=world_size, global_criterion_calls=observer.calls * world_size,
                       mean_scope='all_training_ranks', raw_vfl_before_criterion_weight=True)
        stats['c_decoupled'] = c_stats
        if dist_utils.is_main_process() and kwargs.get('output_dir') is not None:
            with (Path(kwargs['output_dir']) / 'c_training_stats.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(epoch=epoch, completed_epochs=epoch + 1,
                    method=POLICY['method'], **c_stats), allow_nan=False) + '\n')
        return stats

    def preflight(args):
        original_solver, original_write = base.WideEvidenceFull120Solver, base.write_json
        observers = []
        with ExitStack() as stack:
            class PreflightSolver(original_solver):
                def train(self):
                    # Includes EMA deepcopy, strict initialization and original gradient hooks.
                    super().train()
                    observers.append(stack.enter_context(training_supervision(
                        self.model, self.criterion, verify_gradients=True)))

            def write_report(path, payload):
                filename = Path(path).name
                if filename.startswith('preflight_rank') and filename.endswith('.json'):
                    if len(observers) != 1:
                        raise RuntimeError('Expected exactly one preflight solver')
                    payload['c_decoupled'] = observers[0].report(expected_calls=3)
                    stack.close()
                elif filename == 'preflight.json':
                    payload['c_decoupled_passed'] = True
                    _validate_c_preflight(payload)
                original_write(path, payload)

            base.WideEvidenceFull120Solver, base.write_json = PreflightSolver, write_report
            try:
                original_preflight(args)
            finally:
                base.WideEvidenceFull120Solver, base.write_json = original_solver, original_write

    def validate_preflight(report):
        original_validate(report)
        _validate_c_preflight(report)

    base.POLICY = POLICY
    base.train_one_epoch, base.preflight = train_one_epoch, preflight
    base.validate_preflight_report = validate_preflight
    try:
        yield
    finally:
        base.POLICY = original_policy
        base.train_one_epoch, base.preflight = original_epoch, original_preflight
        base.validate_preflight_report = original_validate


def main():
    with runner_patches():
        base.main()


if __name__ == '__main__':
    main()
