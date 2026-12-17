#!/usr/bin/env python3
"""Pair original C-pool VFL with training-only ranking of qualified missed candidates."""
import argparse
from contextlib import ExitStack
import copy
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from tools.c_qualified_missed_ranking import (
    CScoreMLP, CScoreCapture, build_qualified_missed_pairs, qualified_missed_ranking_loss,
)
from tools.train_c_quality_rank_head import (
    build_model, evaluate_model, wide_training_context, validate_cache_counts,
    snapshot_frozen_state, check_frozen_state, write_json,
)
from tools.train_g5_cache_adaptation_pair import capture_torch_rng, restore_torch_rng, same_torch_rng

METHOD = 'original_c_score_mlp_vfl_vs_qualified_missed_pair_ranking'
ARMS = ('control', 'ranking')
WEIGHTS = dict(control=0., ranking=.1)
STEPS, DATA_EPOCH, TRAINABLE_PARAMETERS = 200, 85, 20832
LR = 1e-4
PREFIXES = ('frontend.boundary_encoder.', 'frontend.fusion.', 'frontend.delta_projection.')


def build_pair(args, device):
    cfg, model, metadata = build_model(args)
    if metadata['epoch'] != DATA_EPOCH or round(100*metadata['expected_metrics'][0], 6) != 30.354534:
        raise ValueError('Expected original epoch86 EMA with AP30.354534')
    front = model.frontend
    if (getattr(front, 'rank_by_native_class', False) or front.selection_penalty != 0
            or any(getattr(front, name, None) is not None for name in
                   ('quality_rank_head', 'fine_evidence_head', 'tangent_structure_head',
                    'coarse_geometry_head', 'query_gate'))):
        raise ValueError('Other C interventions must be absent')
    models = dict(control=model, ranking=copy.deepcopy(model))
    if any(not torch.equal(value, models['ranking'].state_dict()[name])
           for name, value in model.state_dict().items()):
        raise RuntimeError('Paired initial detector states differ')
    scorers, captures, frozen = {}, {}, {}
    for arm in ARMS:
        current = models[arm].to(device).eval()
        scorers[arm] = CScoreMLP(current.frontend).eval().requires_grad_(True)
        if sum(parameter.numel() for parameter in scorers[arm].parameters()) != TRAINABLE_PARAMETERS:
            raise RuntimeError('Only the original 20,832 C-scoring parameters may be trained')
        # This helper excludes requires_grad parameters while retaining every buffer.
        frozen[arm] = snapshot_frozen_state(current)
        if any(name in frozen[arm] for name, parameter in current.named_parameters() if parameter.requires_grad):
            raise RuntimeError('Frozen snapshot incorrectly includes active C scoring parameters')
        captures[arm] = CScoreCapture(current)
    criterion = cfg.criterion.to(device).eval()
    if ('vfl' not in criterion.losses or criterion.alpha != .75 or criterion.gamma != 2.
            or criterion.weight_dict.get('loss_vfl') != 1. or criterion.weight_dict.get('loss_ddf', 0.) != 0.):
        raise ValueError('Original VFL alpha.75/gamma2/weight1 and disabled DDF are required')
    metadata.update(method=METHOD, seed=0, data_epoch=DATA_EPOCH, attempted_steps=STEPS,
        arms=dict(control='original complete pool1200 VFL', ranking='same VFL plus0.1 qualified-missed ranking'),
        auxiliary_weights=WEIGHTS, trainable_parameters=TRAINABLE_PARAMETERS, allowed_parameter_prefixes=PREFIXES,
        new_parameters=0, additional_image_sampling=False, inference_graph_unchanged=True,
        original_detector_frozen_except_c_score_mlp=True, original_batchnorm_frozen=True,
        wrapper='external DDP references original C modules; not registered back on model',
        actual_forward='FP32 eval/no_grad; shadow scoring uses detached native evidence, logits and classifier weight',
        supervision='each arm current pool Hungarian plus original full VFL; auxiliary pairs use its current final outputs',
        positive='unselected pool Hungarian positive, coarse IoU>=0.5, C argmax class correct, final budgeted coverage absent',
        negative='lowest C-max-scored selected candidate with no pool Hungarian match and no budgeted final GT contribution',
        gt_normalization='all-rank mean GT count clamped to one',
        pair_normalization='each arm all-rank mean eligible-pair count clamped to one',
        vfl_alpha=criterion.alpha, vfl_gamma=criterion.gamma, vfl_weight=criterion.weight_dict['loss_vfl'],
        logit_gradient_inspection='preflight only; autograd.grad stops at live logits; one combined parameter backward',
        optimizer='AdamW', lr=LR, weight_decay=0., clip_grad_norm=1., dtype='float32',
        train_batch_size=16, val_batch_size=32, image_size=[640, 640],
        num_queries=300, candidate_pool=1200, g5_layers=6, ddf_weight=0.,
        initialization_component='ema.module', evaluation_component='model', new_ema=False,
        original_q_g5_modules_and_detach_rules_preserved=True, preflight_updates_discarded=True,
        no_off_recovery_check='original C weights are updated; disabling the training loss cannot restore source weights',
        checkpoint_payload='original C scoring MLP and optimizer plus source reference',
        further_confirmation_rule='consistent positive AP/APs at100/200 versus original and control; '
                                  'approximately+0.15AP/+0.10APs versus original before further confirmation')
    check_trainable(models, scorers)
    return cfg, models, scorers, captures, criterion, frozen, metadata


def check_trainable(models, scorers):
    for arm in ARMS:
        current = models[arm]
        active = {id(parameter) for parameter in current.parameters() if parameter.requires_grad}
        named = {name for name, parameter in current.named_parameters() if parameter.requires_grad}
        if (active != {id(parameter) for parameter in scorers[arm].parameters()}
                or not all(name.startswith(PREFIXES) for name in named)
                or len(current.state_dict()) != 1284):
            raise RuntimeError('Only original C modules may be active; no new model parameters are allowed')
        if any(module is scorers[arm] for module in current.modules()):
            raise RuntimeError('External scoring wrapper must not be registered on the detector')
        if any(module.training for module in current.modules()
               if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)):
            raise RuntimeError('Original BatchNorm must remain frozen')
        if any(parameter.grad is not None for parameter in current.parameters() if not parameter.requires_grad):
            raise RuntimeError('A frozen original parameter received a gradient')
    if {id(parameter) for parameter in scorers['control'].parameters()} & {
            id(parameter) for parameter in scorers['ranking'].parameters()}:
        raise RuntimeError('Paired scoring modules must not share parameters across arms')


def detector_forward(model, images, inspect=False):
    with torch.no_grad(), wide_training_context(model, checkpoint_encoding=False) as execution:
        output = model(images)
        stats = model.boundary_content.last_stats
        if (not model.first_sampling_enabled or not stats['enabled'] or not stats['dn_exact']
                or stats['dn_queries'] != 0 or output['pred_boxes'].shape[1:] != (300, 4)):
            raise RuntimeError('Original Q and the 300-query evaluation interface must remain active')
        report = validate_cache_counts(execution.report()) if inspect else None
    return output, report


def initial_prediction_check(models, loader, device):
    images = next(iter(loader))[0].to(device)
    original, reports = None, {}
    for arm in ARMS:
        prediction, reports[arm] = detector_forward(models[arm], images, inspect=True)
        if original is not None and any(not torch.equal(original[key], prediction[key])
                                        for key in ('pred_boxes', 'pred_logits')):
            raise RuntimeError('Paired initial predictions must be exactly identical')
        original = prediction
    return dict(pair_predictions_exact=True, execution=reports)


def ranking_logit_gradient(loss, logits, pairs):
    """Inspect the auxiliary signal without traversing shared C parameter/DDP hooks."""
    gradient, = torch.autograd.grad(loss, logits, retain_graph=True)
    if not bool(torch.isfinite(gradient).all()):
        raise RuntimeError('Nonfinite auxiliary logit gradient')
    count = pairs['batch_indices'].numel()
    norm = float(gradient.norm())
    if count:
        batch, positive, labels, negative = (pairs[key] for key in
            ('batch_indices', 'pos_pool_indices', 'pos_labels', 'neg_pool_indices'))
        negative_labels = logits.detach()[batch, negative].argmax(-1)
        if (not norm > 0 or not bool((gradient[batch, positive, labels] < 0).all())
                or not bool((gradient[batch, negative, negative_labels] > 0).all())):
            raise RuntimeError('Ranking must raise qualified GT logits and lower selected-negative live maxima')
    elif norm != 0:
        raise RuntimeError('Empty local pairs must have exactly zero auxiliary logit gradient')
    return dict(local_pairs=count, norm=norm, finite=True, pair_directions_valid=True)


def train_batch(models, scorers, captures, parallel, criterion, optimizers, images, targets, step, inspect):
    normalizer = images.new_tensor(sum(len(target['labels']) for target in targets))
    torch.distributed.all_reduce(normalizer)
    normalizer = float((normalizer/dist_utils.get_world_size()).clamp(min=1))
    rng = capture_torch_rng()
    rows, first_pool, first_output = {}, None, None
    for arm in ARMS:
        if arm == 'ranking':
            restore_torch_rng(rng)
        optimizers[arm].zero_grad(set_to_none=True)
        output, execution = detector_forward(models[arm], images, inspect)
        capture = captures[arm]
        pool = capture.pool
        if pool['logits'].shape[:2] != (images.shape[0], 1200):
            raise RuntimeError('Original 1200-candidate C pool is required')
        if first_pool is None:
            first_pool = {key: pool[key] for key in ('ids', 'base_logits', 'boxes')}
            if step == 0:
                first_output = output
        elif any(not torch.equal(first_pool[key], pool[key]) for key in first_pool):
            raise RuntimeError('C-only learning must preserve paired native candidate pools and coarse boxes')
        if step == 0 and arm == 'ranking' and any(not torch.equal(first_output[key], output[key])
                                                 for key in ('pred_boxes', 'pred_logits')):
            raise RuntimeError('Initial paired training predictions differ')
        actual = dict(pred_logits=pool['logits'], pred_boxes=pool['boxes'])
        with torch.no_grad():
            indices = criterion.matcher(actual, targets)['indices']
            loss_meta = criterion.get_loss_meta_info('vfl', actual, targets, indices)
            pairs = build_qualified_missed_pairs(pool, output, targets, indices)
        inputs = capture.inputs()
        if any(value.requires_grad for value in inputs):
            raise RuntimeError('Shadow scoring inputs must be detached')
        logits = parallel[arm](*inputs)
        if capture.pool is not pool or any(not torch.equal(a, b) for a, b in zip(inputs, capture.inputs())):
            raise RuntimeError('Shadow scoring overwrote actual forward capture')
        error = float((logits.detach()-pool['logits']).abs().max())
        if not torch.allclose(logits.detach(), pool['logits'], rtol=1e-6, atol=1e-6):
            raise RuntimeError('Shadow C scoring differs from actual selection logits')
        local_pairs = pairs['batch_indices'].numel()
        global_pairs = images.new_tensor(local_pairs)
        torch.distributed.all_reduce(global_pairs)
        pair_normalizer = float((global_pairs/dist_utils.get_world_size()).clamp(min=1))
        vfl = criterion.loss_labels_vfl(dict(actual, pred_logits=logits), targets,
            indices, normalizer, **loss_meta)['loss_vfl'] * criterion.weight_dict['loss_vfl']
        auxiliary = qualified_missed_ranking_loss(logits, pairs, pair_normalizer)
        loss = vfl + WEIGHTS[arm]*auxiliary
        if any(not bool(torch.isfinite(value)) for value in (vfl, auxiliary, loss)):
            raise RuntimeError('Nonfinite C VFL or ranking loss')
        inspection = ranking_logit_gradient(auxiliary, logits, pairs) if inspect else None
        if inspect:
            squared_norm = images.new_tensor(inspection['norm']**2)
            torch.distributed.all_reduce(squared_norm)
            inspection['global_norm'] = float(squared_norm.sqrt())
            inspection['weighted_global_norm'] = WEIGHTS[arm]*inspection['global_norm']
        loss.backward()
        if any(parameter.grad is None for parameter in scorers[arm].parameters()):
            raise RuntimeError('All original C scoring parameters must receive combined gradients')
        gradients = torch.cat([parameter.grad.flatten() for parameter in scorers[arm].parameters()])
        if not bool(torch.isfinite(gradients).all()) or not float(gradients.norm()) > 0:
            raise RuntimeError('C scoring gradients must be finite and nonzero')
        sync_error = None
        if inspect:
            average = gradients.clone()
            torch.distributed.all_reduce(average)
            average.div_(dist_utils.get_world_size())
            sync_error = float((gradients-average).abs().max())
            if not torch.allclose(gradients, average, rtol=1e-5, atol=1e-7):
                raise RuntimeError('C scoring gradients are not synchronized across ranks')
            check_trainable(models, scorers)
        norm = float(torch.nn.utils.clip_grad_norm_(scorers[arm].parameters(), 1.))
        if not math.isfinite(norm):
            raise RuntimeError('Nonfinite FP32 C scoring gradient norm')
        global_losses = torch.stack((vfl.detach(), auxiliary.detach(), loss.detach()))
        torch.distributed.all_reduce(global_losses)
        global_losses.div_(dist_utils.get_world_size())
        rows[arm] = dict(loss=float(loss.detach()), vfl=float(vfl.detach()),
            ranking_loss=float(auxiliary.detach()), weighted_ranking_loss=WEIGHTS[arm]*float(auxiliary.detach()),
            global_mean_vfl=float(global_losses[0]), global_mean_ranking_loss=float(global_losses[1]),
            global_mean_total_loss=float(global_losses[2]), gt_normalizer=normalizer,
            local_pairs=local_pairs, global_pairs=int(global_pairs), pair_normalizer=pair_normalizer,
            ranking_logit_gradient=inspection, preclip_norm=norm, gradient_sync_max_abs=sync_error,
            actual_shadow_logit_max_abs_error=error, execution=execution)
        after = capture_torch_rng()
        if arm == 'control':
            control_after = after
        elif not same_torch_rng(control_after, after):
            raise RuntimeError('Paired execution consumed different Torch RNG trajectories')
    if step == 0 and (rows['control']['vfl'] != rows['ranking']['vfl']
                      or rows['control']['ranking_loss'] != rows['ranking']['ranking_loss']):
        raise RuntimeError('Initial paired supervision must differ only by the fixed auxiliary weight')
    for optimizer in optimizers.values():
        optimizer.step()
    return rows


def evaluate_arm(cfg, model, criterion, loader, device, arm, step):
    result = evaluate_model(cfg, model, criterion, loader, device, DATA_EPOCH)
    result.update(arm=arm, scoring_intervention=step > 0, original_c_scoring_weights_updated=step > 0,
                  frozen_except_original_c_score_mlp=True, trainable_parameters=TRAINABLE_PARAMETERS,
                  new_parameters=0, inference_graph_unchanged=True)
    return result


def save_evaluation(cfg, models, scorers, criterion, optimizers, loader, device, output, step, metadata):
    results = {arm: evaluate_arm(cfg, models[arm], criterion, loader, device, arm, step) for arm in ARMS}
    comparison = dict(step=step, cases=results,
        ranking_minus_control_points=[100*(a-b) for a, b in zip(results['ranking']['metrics12'], results['control']['metrics12'])],
        delta_initial_points={arm: [100*(a-b) for a, b in zip(results[arm]['metrics12'], metadata['expected_metrics'])]
                              for arm in ARMS})
    if dist_utils.is_main_process():
        write_json(output/f'comparison_step_{step:03d}.json', comparison)
        for arm in ARMS:
            torch.save(dict(c_score_mlp={key: value.detach().cpu() for key, value in scorers[arm].state_dict().items()},
                optimizer=optimizers[arm].state_dict(), arm=arm, step=step, method=METHOD,
                source_checkpoint=metadata['checkpoint'], source_component='ema.module',
                initialization=metadata, metrics=results[arm], frozen_except_original_c_score_mlp=True),
                output/f'{arm}_step_{step:03d}.pth')
        print(json.dumps(dict(step=step, ranking_minus_control_points=comparison['ranking_minus_control_points'],
                              delta_initial_points=comparison['delta_initial_points'])), flush=True)
    torch.distributed.barrier()
    return comparison


def run(args):
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected exactly one complete eight-GPU node')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    output = args.output.resolve()
    if rank == 0:
        if args.phase == 'preflight':
            output.mkdir(parents=True, exist_ok=False)
        else:
            report = json.loads((output/'preflight.json').read_text())
            metadata = report['initialization']
            if (not report['passed'] or len(report['ranks']) != 8 or metadata['method'] != METHOD
                    or metadata['checkpoint'] != str(args.checkpoint.resolve())
                    or metadata['config'] != str(args.config.resolve())
                    or metadata['trainable_parameters'] != TRAINABLE_PARAMETERS or metadata['lr'] != LR
                    or metadata['auxiliary_weights'] != WEIGHTS or metadata['attempted_steps'] != STEPS
                    or not report['ranking_signal_observed'] or (output/'training_started.json').exists()):
                raise ValueError('Training requires this experiment\'s passed preflight and fresh output')
    torch.distributed.barrier()
    cfg, models, scorers, captures, criterion, frozen, metadata = build_pair(args, device)
    val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    val_loader.generator = torch.Generator().manual_seed(100000+rank)
    attempts = 2 if args.phase == 'preflight' else STEPS
    with ExitStack() as stack:
        for capture in captures.values():
            stack.enter_context(capture)
        if args.phase == 'preflight':
            initial_check = initial_prediction_check(models, val_loader, device)
            initial = {arm: evaluate_arm(cfg, models[arm], criterion, val_loader, device, arm, 0) for arm in ARMS}
            if any(case['metrics12'] != metadata['expected_metrics'] for case in initial.values()):
                raise RuntimeError('Initial paired models must exactly reproduce all twelve source metrics')
            if rank == 0:
                write_json(output/'initial_evaluation.json', dict(cases=initial, source_metrics_exact=True, **initial_check))
                write_json(output/'settings.json', metadata)
                write_json(output/'source.json', dict(source=str(ROOT), entry=str(Path(__file__).resolve()),
                    module=str(ROOT/'tools/c_qualified_missed_ranking.py'), config=metadata['config'],
                    checkpoint=metadata['checkpoint'], reference=str(args.reference.resolve())))
        parallel = {arm: torch.nn.parallel.DistributedDataParallel(scorers[arm], device_ids=[device.index],
                    broadcast_buffers=False) for arm in ARMS}
        optimizers = {arm: torch.optim.AdamW(scorers[arm].parameters(), lr=LR,
                     weight_decay=0., betas=(.9, .999)) for arm in ARMS}
        train_loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
        train_loader.generator = torch.Generator().manual_seed(rank)
        train_loader.sampler.seed = 0
        train_loader.set_epoch(DATA_EPOCH)
        train_loader.sampler.set_epoch(DATA_EPOCH)
        if len(train_loader) != 404 or train_loader.batch_size != 2:
            raise ValueError('Expected 404 batches with global batch16')
        dist_utils.setup_seed(rank)
        iterator = iter(train_loader)
        traces, checks, evaluations = [], [], {}
        signal_steps = 0
        start = time.monotonic()
        if rank == 0 and args.phase == 'train':
            write_json(output/'training_started.json', metadata)
        for step in range(attempts):
            images, targets = next(iterator)
            if tuple(images.shape[-2:]) != (640, 640):
                raise RuntimeError('The short pair requires existing fixed640 late-stage augmentation')
            traces.append([int(target['image_id']) for target in targets])
            images = images.to(device)
            targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                        for key, value in target.items()} for target in targets]
            rows = train_batch(models, scorers, captures, parallel, criterion, optimizers,
                               images, targets, step, inspect=args.phase == 'preflight')
            signal_steps += int(rows['ranking']['global_pairs'] > 0)
            row = dict(step=step+1, successful_updates=step+1, skipped_updates=0, arms=rows,
                       paired_torch_rng_exact=True, elapsed_seconds=time.monotonic()-start)
            if args.phase == 'preflight':
                checks.append(row)
            if rank == 0:
                with (output/f'{args.phase}_metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                if step == 0 or (step+1) % 20 == 0:
                    print(json.dumps(dict(phase=args.phase, step=step+1,
                        losses={arm: rows[arm]['loss'] for arm in ARMS},
                        global_pairs={arm: rows[arm]['global_pairs'] for arm in ARMS},
                        elapsed_seconds=row['elapsed_seconds'])), flush=True)
            del images, targets
            if args.phase == 'train' and step+1 in (100, 200):
                evaluations[str(step+1)] = save_evaluation(cfg, models, scorers, criterion,
                    optimizers, val_loader, device, output, step+1, metadata)
        if args.phase == 'preflight' and not signal_steps:
            raise RuntimeError('Two-step preflight did not observe any global qualified ranking pair')
        for arm in ARMS:
            check_frozen_state(models[arm], frozen[arm])
        check_trainable(models, scorers)
        gathered = dist_utils.all_gather(dict(rank=rank, successful_updates=attempts, skipped_updates=0,
            frozen_parameters_and_all_buffers_exact=True, records=checks, input_trace=traces))
        if rank == 0:
            summary = dict(passed=True, phase=args.phase, initialization=metadata, ranks=gathered,
                successful_updates=attempts, skipped_updates=0, frozen_state_exact=True,
                ranking_signal_observed=signal_steps > 0, ranking_signal_steps=signal_steps,
                preflight_updates_discarded=args.phase == 'preflight', elapsed_seconds=time.monotonic()-start)
            write_json(output/f'{args.phase}.json', summary)
            if args.phase == 'train':
                write_json(output/'final_comparison.json', dict(summary, evaluations=evaluations))
            print(json.dumps(dict(phase=args.phase, passed=True, successful_updates=attempts)), flush=True)
    dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--phase', choices=('preflight', 'train'), required=True)
    args = parser.parse_args()
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        if torch.distributed.is_initialized():
            os._exit(1)  # Let torchrun terminate peer ranks instead of waiting in cleanup collectives.
        raise


if __name__ == '__main__':
    main()
