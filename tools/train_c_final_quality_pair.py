#!/usr/bin/env python3
"""Paired 200-step C final-quality supervision after a passed target probe."""
import json
import math
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import train_c_native_anchor_pair as pair
from tools.c_final_quality import CFinalQualityContext

PREFIXES = ('frontend.boundary_encoder.', 'frontend.fusion.', 'frontend.delta_projection.')
AUXILIARY_WEIGHT = .1
METHOD = 'C selected-candidate final-decoder quality auxiliary VFL'
_build_pair, _run = pair.build_pair, pair.run


def diagnostic_path(args):
    value = os.environ.get('C_FINAL_QUALITY_DIAGNOSTIC')
    return Path(value) if value else args.output.parent / 'diagnostic' / 'report.json'


def build_pair(args, device):
    cfg, models, criteria, frozen, optimizers, metadata = _build_pair(args, device)
    for model in models.values():
        count = sum(p.numel() for name, p in model.named_parameters() if name.startswith(PREFIXES))
        if count != 20832:
            raise ValueError('Expected exactly 20,832 existing C score parameters')
    metadata.update(method=METHOD, auxiliary_weight=AUXILIARY_WEIGHT,
        auxiliary_parameter_prefixes=list(PREFIXES), auxiliary_parameter_count=20832,
        diagnostic_report=str(diagnostic_path(args).resolve()),
        arm_meanings=dict(control='original detection supervision',
                          anchored='original supervision plus 0.1 final-quality auxiliary VFL'),
        legacy_anchor_weight_field='auxiliary VFL weight; no native-score anchoring is used',
        native_score_anchor_weight=0., additional_parameters=0,
        additional_image_sampling=False, inference_operations_unchanged=True,
        direct_auxiliary_gradients_limited_to_c_score=True,
        original_losses_and_sampler_gradient_rule_unchanged=True,
        global_gradient_clipping='original joint clip 0.1; its scale can indirectly affect other parameters')
    return cfg, models, criteria, frozen, optimizers, metadata


def inspect_auxiliary(model, context):
    active = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    values = torch.autograd.grad(context.last_auxiliary, tuple(p for _, p in active),
                                 retain_graph=True, allow_unused=True)
    leaked = [name for (name, _), value in zip(active, values)
              if not name.startswith(PREFIXES) and value is not None]
    if leaked:
        raise RuntimeError(f'Auxiliary gradient escaped C score branch: {leaked}')
    score_values = []
    count = 0
    for (name, parameter), value in zip(active, values):
        if not name.startswith(PREFIXES):
            continue
        count += parameter.numel()
        if value is None or not torch.isfinite(value).all():
            raise RuntimeError(f'Missing or nonfinite direct auxiliary gradient: {name}')
        score_values.append(value.detach().float().flatten())
    norm = float(torch.cat(score_values).norm())
    if count != 20832 or not math.isfinite(norm) or norm <= 0:
        raise RuntimeError('Expected finite nonzero gradients on the 20,832 C score parameters')
    return dict(direct_auxiliary_gradient_isolated=True, auxiliary_parameter_count=count,
                auxiliary_gradient_norm=norm, weighted_auxiliary_gradient_norm=AUXILIARY_WEIGHT * norm)


def synchronized_score_gradient(model):
    gradients = []
    for name, parameter in model.named_parameters():
        if name.startswith(PREFIXES):
            if parameter.grad is None:
                raise RuntimeError(f'Missing combined C score gradient: {name}')
            gradients.append(parameter.grad.detach().float().flatten())
    actual = torch.cat(gradients)
    expected = actual.clone()
    torch.distributed.all_reduce(expected)
    expected.div_(pair.dist_utils.get_world_size())
    if not torch.isfinite(actual).all() or not torch.allclose(actual, expected, rtol=1e-4, atol=1e-6):
        raise RuntimeError('Combined C score gradients must agree across all ranks before clipping')
    return dict(c_score_gradient_synchronized=True,
                preclip_c_score_gradient_norm=float(actual.norm()),
                max_c_score_sync_difference=float((actual - expected).abs().max()))


def train_batch(models, parallel, criteria, optimizers, scalers, routes, anchors,
                images, targets, step, inspect=False):
    rng_before = pair.capture_torch_rng()
    rows, signatures = {}, {}
    finite = True
    for arm in pair.ARMS:
        if arm == 'anchored':
            pair.restore_torch_rng(rng_before)
        model, criterion = models[arm], criteria[arm]
        pair.training_mode(model)
        criterion.train()
        optimizer, scaler, context = optimizers[arm], scalers[arm], anchors[arm]
        optimizer.zero_grad(set_to_none=True)
        inspection = {}
        with pair.wide_training_context(model, checkpoint_encoding=True) as execution:
            with torch.autocast('cuda'):
                predictions = parallel[arm](images, targets=targets)
            stats = model.boundary_content.last_stats
            if not stats['dn_exact'] or stats['dn_queries'] <= 0 or not stats['enabled']:
                raise RuntimeError('The full Q and untouched DN prefix must remain active')
            with torch.autocast('cuda', enabled=False):
                losses = criterion(predictions, targets, epoch=pair.DATA_EPOCH, step=step,
                    global_step=pair.DATA_EPOCH * 404 + step, epoch_step=404)
            if not any('_dn_' in key for key in losses) or not any('_aux_' in key for key in losses):
                raise RuntimeError('Full auxiliary and DN losses are required')
            if any(float(value.detach()) != 0 for key, value in losses.items() if 'loss_ddf' in key):
                raise RuntimeError('DDF must remain disabled')
            if context.last_auxiliary is None or not bool(torch.isfinite(context.last_auxiliary)):
                raise RuntimeError('Nonfinite or missing unweighted auxiliary VFL')
            if step == 0:
                signatures[arm] = dict(pred_boxes=predictions['pred_boxes'].detach().cpu(),
                    pred_logits=predictions['pred_logits'].detach().cpu(),
                    losses={key: value.detach().cpu() for key, value in losses.items()},
                    expected_auxiliary=(context.last_auxiliary.detach() * pair.WEIGHTS[arm]).cpu())
            objective = sum(losses.values())
            if not bool(torch.isfinite(objective)):
                raise RuntimeError('Nonfinite full loss before either optimizer updates')
            if inspect and arm == 'anchored':
                inspection.update(inspect_auxiliary(model, context))
            routes[arm].prepare(losses, scaler.get_scale())
            scaler.scale(objective).backward()
            if inspect:
                cache_report = pair.validate_cache_counts(execution.report())
        scaler.unscale_(optimizer)
        if inspect:
            expected_sampler = routes[arm].last_target.clone()
            torch.distributed.all_reduce(expected_sampler)
            expected_sampler.div_(pair.dist_utils.get_world_size() * scaler.get_scale())
            if not torch.allclose(model.first_sampling_head.projection.weight.grad,
                                  expected_sampler, rtol=1e-4, atol=1e-6):
                raise RuntimeError('The original sampler final-localization gradient rule changed')
            inspection.update(synchronized_score_gradient(model))
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), .1))
        finite = finite and math.isfinite(norm)
        rows[arm] = dict(loss=float(objective.detach()), preclip_norm=norm,
                         anchor=dict(context.last_stats), dn_queries=stats['dn_queries'])
        if inspect:
            gradients = {prefix: pair.gradient_norm(model, prefix) for prefix in (
                'backbone.', 'encoder.', 'decoder.enc_score_head.', 'frontend.delta_projection.',
                'first_sampling_head.', 'boundary_content.', 'refiner.heads.0.projection.')}
            if not all(math.isfinite(value) and value > 0 for value in gradients.values()):
                raise RuntimeError(f'Missing/nonfinite required gradients: {gradients}')
            if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                raise RuntimeError('A frozen parameter acquired a gradient')
            rows[arm].update(gradient_norms=gradients, execution=cache_report,
                            sampler_gradient_rule_verified=True, quality_gradient_checks=inspection)
        after = pair.capture_torch_rng()
        if arm == 'control':
            rng_after = after
        elif not pair.same_torch_rng(rng_after, after):
            raise RuntimeError('Paired forwards consumed different random trajectories')
        del predictions, losses, objective
    if step == 0:
        first, second = (signatures[arm] for arm in pair.ARMS)
        if not all(torch.equal(first[key], second[key]) for key in ('pred_logits', 'pred_boxes')):
            raise RuntimeError('First paired training predictions must be identical')
        if first['losses'].keys() != second['losses'].keys() or 'loss_c_final_quality' not in first['losses']:
            raise RuntimeError('Both arms need the same original losses and one auxiliary entry')
        exact = {key: torch.equal(value, second['losses'][key])
                 for key, value in first['losses'].items() if key != 'loss_c_final_quality'}
        if not all(exact.values()):
            raise RuntimeError(f'Original loss changed: {[k for k, same in exact.items() if not same]}')
        if float(first['losses']['loss_c_final_quality']) != 0:
            raise RuntimeError('Control auxiliary loss must be zero')
        if not torch.equal(second['losses']['loss_c_final_quality'], second['expected_auxiliary']):
            raise RuntimeError('Quality loss must equal 0.1 times the unweighted auxiliary VFL')
        rows['initial_comparison'] = dict(predictions_exact=True, unchanged_loss_count=len(exact),
            all_original_losses_exact=True, only_changed_loss='loss_c_final_quality',
            auxiliary_formula_verified=True, encoder_vfl_exact=True)
    flag = torch.tensor(int(finite), dtype=torch.int32, device=images.device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    stepped = pair.paired_optimizer_step(
        dict(control=optimizers['control'], shared=optimizers['anchored']),
        dict(control=scalers['control'], shared=scalers['anchored']), bool(flag.item()))
    return rows, stepped


def run(args):
    path = diagnostic_path(args)
    report = json.loads(path.read_text())
    if (not report.get('passed') or not report.get('proceed_to_short_pair')
            or report.get('weight') != AUXILIARY_WEIGHT
            or Path(report['initialization']['checkpoint']).resolve() != args.checkpoint.resolve()):
        raise ValueError('A passed, responsive diagnostic with the same checkpoint and weight is required')
    if args.phase == 'train':
        preflight = json.loads((args.output / 'preflight.json').read_text())
        metadata = preflight['initialization']
        if metadata.get('method') != METHOD or metadata.get('auxiliary_weight') != AUXILIARY_WEIGHT:
            raise ValueError('Training requires this final-quality method\'s own preflight')
    return _run(args)


def main():
    original = (pair.CNativeScoreAnchor, pair.WEIGHTS, pair.build_pair, pair.train_batch, pair.run, pair.__doc__)
    pair.__doc__ = __doc__
    pair.CNativeScoreAnchor = CFinalQualityContext
    pair.WEIGHTS = dict(control=0., anchored=AUXILIARY_WEIGHT)
    pair.build_pair, pair.train_batch, pair.run = build_pair, train_batch, run
    try:
        pair.main()
    finally:
        (pair.CNativeScoreAnchor, pair.WEIGHTS, pair.build_pair,
         pair.train_batch, pair.run, pair.__doc__) = original


if __name__ == '__main__':
    main()
