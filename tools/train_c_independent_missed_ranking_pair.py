#!/usr/bin/env python3
"""Frozen-original-C pair with an independent scalar selection head and missed-pair ranking."""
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
from tools.c_independent_missed_ranking import (
    install_independent_missed_head, IndependentMissedCapture, independent_proxy_logits,
    build_independent_missed_pairs,
)
from tools.c_qualified_missed_ranking import qualified_missed_ranking_loss
from tools.train_c_qualified_missed_ranking_pair import detector_forward, ranking_logit_gradient
from tools.train_c_quality_rank_head import (
    build_model, evaluate_model, snapshot_frozen_state, check_frozen_state, write_json,
)
from tools.train_g5_cache_adaptation_pair import capture_torch_rng, restore_torch_rng, same_torch_rng

METHOD = 'frozen_c_independent_joint_scalar_vfl_vs_qualified_missed_ranking'
ARMS = ('control', 'ranking')
WEIGHTS = dict(control=0., ranking=.1)
STEPS, DATA_EPOCH, HEAD_PARAMETERS = 200, 85, 9281
LR = 1e-3


def build_pair(args, device):
    cfg, model, metadata = build_model(args)
    if metadata['epoch'] != DATA_EPOCH or round(100*metadata['expected_metrics'][0], 6) != 30.354534:
        raise ValueError('Expected original epoch86 EMA with AP30.354534')
    front = model.frontend
    if (getattr(front, 'rank_by_native_class', False) or front.selection_penalty != 0
            or any(getattr(front, name, None) is not None for name in
                   ('quality_rank_head', 'fine_evidence_head', 'tangent_structure_head',
                    'coarse_geometry_head', 'query_gate'))):
        raise ValueError('Other C interventions must be absent before head installation')
    models = dict(control=model, ranking=copy.deepcopy(model))
    if any(not torch.equal(value, models['ranking'].state_dict()[name])
           for name, value in model.state_dict().items()):
        raise RuntimeError('Paired original detector states differ')
    frozen = {arm: snapshot_frozen_state(current) for arm, current in models.items()}
    heads, captures = {}, {}
    torch.manual_seed(0)
    for arm in ARMS:
        current = models[arm].to(device).eval()
        heads[arm] = install_independent_missed_head(current).float().eval()
        if heads[arm].mode != 'joint_mlp' or sum(parameter.numel() for parameter in heads[arm].parameters()) != HEAD_PARAMETERS:
            raise RuntimeError('Use only the existing 9,281-parameter joint_mlp head')
        captures[arm] = IndependentMissedCapture(current)
    heads['ranking'].load_state_dict(heads['control'].state_dict(), strict=True)
    if any(not torch.equal(value, heads['ranking'].state_dict()[name])
           for name, value in heads['control'].state_dict().items()):
        raise RuntimeError('Paired new head initializations differ')
    if any(torch.count_nonzero(parameter) for parameter in heads['control'].projection[-1].parameters()):
        raise RuntimeError('Independent head output layer must start at exact zero')
    criterion = cfg.criterion.to(device).eval()
    if ('vfl' not in criterion.losses or criterion.alpha != .75 or criterion.gamma != 2.
            or criterion.weight_dict.get('loss_vfl') != 1. or criterion.weight_dict.get('loss_ddf', 0.) != 0.):
        raise ValueError('Original VFL alpha.75/gamma2/weight1 and disabled DDF are required')
    metadata.update(method=METHOD, seed=0, data_epoch=DATA_EPOCH, attempted_steps=STEPS,
        arms=dict(control='independent scalar selection head, original full proxy VFL',
                  ranking='identical head and proxy VFL plus0.1 qualified-missed ranking'),
        auxiliary_weights=WEIGHTS, head_parameters=HEAD_PARAMETERS, new_parameters=HEAD_PARAMETERS,
        head_mode='joint_mlp', inputs='detached original C fusion32 and normalized encoder memory256',
        paired_head_initialization_exact=True, output_layer_initialization='zero',
        original_detector_frozen=True, original_batchnorm_frozen=True, original_c_scoring_frozen=True,
        additional_image_sampling=False, intervention='scalar residual changes selection scores only',
        original_pool_class_logits_boxes_memory_and_boundary_evidence_unchanged=True,
        proxy_logits='original detached C logits plus identical per-candidate scalar selection-score residual',
        proxy_is_training_only=True, actual_max_proxy_equals_selection_scores=True,
        matching='fixed original C pool logits and boxes; never proxy logits',
        positive='unselected original-C-correct pool match, coarseIoU>=0.5 and current budgeted final GT missed',
        negative='lowest actual selection score among selected nonmatched candidates without final GT contribution',
        gt_normalization='all-rank mean GT count clamped to one',
        pair_normalization='each arm all-rank mean eligible-pair count clamped to one',
        vfl_alpha=criterion.alpha, vfl_gamma=criterion.gamma, vfl_weight=criterion.weight_dict['loss_vfl'],
        logit_gradient_inspection='preflight only, stop at proxy logits; one combined parameter backward',
        optimizer='AdamW', lr=LR, weight_decay=0., clip_grad_norm=1., dtype='float32',
        prior_24966_comparison='LR and trainable structure differ; not a one-variable causal comparison',
        train_batch_size=16, val_batch_size=32, image_size=[640, 640],
        num_queries=300, candidate_pool=1200, g5_layers=6, ddf_weight=0.,
        initialization_component='ema.module', evaluation_component='model', new_ema=False,
        original_q_g5_modules_and_detach_rules_preserved=True, preflight_updates_discarded=True,
        off_comparison='valid original-source control because every original parameter and buffer is frozen',
        checkpoint_payload='independent head/optimizer plus original checkpoint reference',
        further_confirmation_rule='consistent positive AP/APs at100/200 versus original and control; '
                                  'approximately+0.15AP/+0.10APs versus original before further confirmation')
    check_trainable(models, heads)
    return cfg, models, heads, captures, criterion, frozen, metadata


def check_trainable(models, heads):
    for arm in ARMS:
        current = models[arm]
        active = {id(parameter) for parameter in current.parameters() if parameter.requires_grad}
        if active != {id(parameter) for parameter in heads[arm].parameters()} or current.frontend.quality_rank_head is not heads[arm]:
            raise RuntimeError('Only the newly registered independent head may be trainable')
        if any(module.training for module in current.modules()
               if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)):
            raise RuntimeError('All original BatchNorm statistics must remain frozen')
        if any(parameter.grad is not None for parameter in current.parameters() if not parameter.requires_grad):
            raise RuntimeError('An original frozen parameter received a gradient')
    if {id(parameter) for parameter in heads['control'].parameters()} & {
            id(parameter) for parameter in heads['ranking'].parameters()}:
        raise RuntimeError('Independent paired heads must not share parameters')


def capture_native(capture):
    values = {key: capture.pool[key] for key in ('ids', 'base_logits', 'logits', 'boxes', 'memory')}
    values.update(raw_evidence=capture.raw_evidence, fused_evidence=capture.fused_evidence)
    return values


def check_native_exact(first, capture):
    current = capture_native(capture)
    if any(not torch.equal(value, current[key]) for key, value in first.items()):
        raise RuntimeError('Independent ranking changed original pool classes/boxes/memory or original boundary evidence')


def initial_prediction_check(models, heads, captures, loader, device):
    images = next(iter(loader))[0].to(device)
    first, reports = None, {}
    for arm in ARMS:
        heads[arm].enabled = False
        original, _ = detector_forward(models[arm], images, inspect=True)
        native = capture_native(captures[arm])
        original_selected = captures[arm].pool['selected_local']
        heads[arm].enabled = True
        enabled, execution = detector_forward(models[arm], images, inspect=True)
        check_native_exact(native, captures[arm])
        if (not torch.equal(original_selected, captures[arm].pool['selected_local'])
                or any(not torch.equal(original[key], enabled[key]) for key in ('pred_logits', 'pred_boxes'))):
            raise RuntimeError('Zero independent head must exactly reproduce original selection and predictions')
        if first is not None and any(not torch.equal(first[key], enabled[key]) for key in ('pred_logits', 'pred_boxes')):
            raise RuntimeError('Initial paired predictions differ')
        first = enabled
        reports[arm] = dict(on_off_predictions_exact=True, original_pool_and_evidence_exact=True, execution=execution)
    return dict(pair_predictions_exact=True, arms=reports)


def head_gradient_report(head, step):
    if any(parameter.grad is None for parameter in head.parameters()):
        raise RuntimeError('All independent head parameters must participate in the loss')
    gradients = torch.cat([parameter.grad.flatten() for parameter in head.parameters()])
    if not bool(torch.isfinite(gradients).all()) or not float(gradients.norm()) > 0:
        raise RuntimeError('Independent head gradients must be finite and nonzero')
    projection_norm = float(torch.cat([parameter.grad.flatten() for parameter in head.projection[0].parameters()]).norm())
    readout_norm = float(torch.cat([parameter.grad.flatten() for parameter in head.projection[-1].parameters()]).norm())
    if not readout_norm > 0 or (step > 0 and not projection_norm > 0):
        raise RuntimeError('Readout needs a gradient immediately and input projection after the first update')
    return gradients, dict(input_projection_gradient_norm=projection_norm, readout_gradient_norm=readout_norm)


def train_batch(models, heads, captures, parallel, criterion, optimizers, images, targets, step, inspect):
    normalizer = images.new_tensor(sum(len(target['labels']) for target in targets))
    torch.distributed.all_reduce(normalizer)
    normalizer = float((normalizer/dist_utils.get_world_size()).clamp(min=1))
    rng = capture_torch_rng()
    rows, first_native = {}, None
    for arm in ARMS:
        if arm == 'ranking':
            restore_torch_rng(rng)
        optimizers[arm].zero_grad(set_to_none=True)
        output, execution = detector_forward(models[arm], images, inspect)
        capture, pool = captures[arm], captures[arm].pool
        if pool['logits'].shape[:2] != (images.shape[0], 1200):
            raise RuntimeError('Original C pool1200 is required')
        if first_native is None:
            first_native = capture_native(capture)
        else:
            check_native_exact(first_native, capture)
        actual = dict(pred_logits=pool['logits'], pred_boxes=pool['boxes'])
        with torch.no_grad():
            indices = criterion.matcher(actual, targets)['indices']
            loss_meta = criterion.get_loss_meta_info('vfl', actual, targets, indices)
            pairs = build_independent_missed_pairs(pool, output, targets, indices)
        inputs = capture.inputs()
        if any(value.requires_grad for value in inputs):
            raise RuntimeError('Independent head inputs must be detached')
        live_scores = parallel[arm](*inputs)
        proxy = independent_proxy_logits(pool['logits'], live_scores)
        if capture.pool is not pool:
            raise RuntimeError('Shadow head overwrote actual pool capture')
        score_error = float((live_scores.detach()-pool['selection_scores']).abs().max())
        proxy_error = float((proxy.detach().amax(-1)-pool['selection_scores']).abs().max())
        if score_error > 1e-6 or proxy_error > 1e-6:
            raise RuntimeError('Shadow scores or proxy maxima disagree with actual selection scores')
        local_pairs = pairs['batch_indices'].numel()
        global_pairs = images.new_tensor(local_pairs)
        torch.distributed.all_reduce(global_pairs)
        pair_normalizer = float((global_pairs/dist_utils.get_world_size()).clamp(min=1))
        vfl = criterion.loss_labels_vfl(dict(actual, pred_logits=proxy), targets,
            indices, normalizer, **loss_meta)['loss_vfl'] * criterion.weight_dict['loss_vfl']
        auxiliary = qualified_missed_ranking_loss(proxy, pairs, pair_normalizer)
        loss = vfl + WEIGHTS[arm]*auxiliary
        if any(not bool(torch.isfinite(value)) for value in (vfl, auxiliary, loss)):
            raise RuntimeError('Nonfinite proxy VFL or ranking loss')
        inspection = ranking_logit_gradient(auxiliary, proxy, pairs) if inspect else None
        if inspect:
            squared_norm = images.new_tensor(inspection['norm']**2)
            torch.distributed.all_reduce(squared_norm)
            inspection['global_norm'] = float(squared_norm.sqrt())
            inspection['weighted_global_norm'] = WEIGHTS[arm]*inspection['global_norm']
        loss.backward()
        gradients, gradient_report = head_gradient_report(heads[arm], step)
        sync_error = None
        if inspect:
            average = gradients.clone()
            torch.distributed.all_reduce(average)
            average.div_(dist_utils.get_world_size())
            sync_error = float((gradients-average).abs().max())
            if not torch.allclose(gradients, average, rtol=1e-5, atol=1e-7):
                raise RuntimeError('Independent head gradients are not synchronized across ranks')
            check_trainable(models, heads)
        norm = float(torch.nn.utils.clip_grad_norm_(heads[arm].parameters(), 1.))
        if not math.isfinite(norm):
            raise RuntimeError('Nonfinite FP32 independent head gradient norm')
        global_losses = torch.stack((vfl.detach(), auxiliary.detach(), loss.detach()))
        torch.distributed.all_reduce(global_losses)
        global_losses.div_(dist_utils.get_world_size())
        residual = live_scores.detach()-pool['logits'].amax(-1)
        rows[arm] = dict(loss=float(loss.detach()), vfl=float(vfl.detach()),
            ranking_loss=float(auxiliary.detach()), weighted_ranking_loss=WEIGHTS[arm]*float(auxiliary.detach()),
            global_mean_vfl=float(global_losses[0]), global_mean_ranking_loss=float(global_losses[1]),
            global_mean_total_loss=float(global_losses[2]), gt_normalizer=normalizer,
            local_pairs=local_pairs, global_pairs=int(global_pairs), pair_normalizer=pair_normalizer,
            ranking_logit_gradient=inspection, preclip_norm=norm, gradient_sync_max_abs=sync_error,
            actual_shadow_score_max_abs_error=score_error, proxy_max_vs_actual_score_max_abs_error=proxy_error,
            residual_abs_mean=float(residual.abs().mean()), residual_abs_max=float(residual.abs().max()),
            original_pool_classes_boxes_memory_and_evidence_exact=True, execution=execution, **gradient_report)
        after = capture_torch_rng()
        if arm == 'control':
            control_after = after
        elif not same_torch_rng(control_after, after):
            raise RuntimeError('Paired execution consumed different Torch RNG trajectories')
    if step == 0 and (rows['control']['vfl'] != rows['ranking']['vfl']
                      or rows['control']['ranking_loss'] != rows['ranking']['ranking_loss']):
        raise RuntimeError('Initial paired losses must differ only by the fixed ranking weight')
    for optimizer in optimizers.values():
        optimizer.step()
    return rows


def evaluate_arm(cfg, model, head, criterion, loader, device, arm):
    result = evaluate_model(cfg, model, criterion, loader, device, DATA_EPOCH)
    result.update(arm=arm, scoring_intervention=head.enabled, original_detector_frozen=True,
                  original_c_scoring_frozen=True, head_parameters=HEAD_PARAMETERS,
                  original_pool_class_logits_unchanged=True, independent_selection_head_enabled=head.enabled)
    return result


def save_evaluation(cfg, models, heads, criterion, optimizers, loader, device, output, step, metadata):
    results = {arm: evaluate_arm(cfg, models[arm], heads[arm], criterion, loader, device, arm) for arm in ARMS}
    comparison = dict(step=step, cases=results,
        ranking_minus_control_points=[100*(a-b) for a, b in zip(results['ranking']['metrics12'], results['control']['metrics12'])],
        delta_initial_points={arm: [100*(a-b) for a, b in zip(results[arm]['metrics12'], metadata['expected_metrics'])]
                              for arm in ARMS})
    if dist_utils.is_main_process():
        write_json(output/f'comparison_step_{step:03d}.json', comparison)
        for arm in ARMS:
            torch.save(dict(head={key: value.detach().cpu() for key, value in heads[arm].state_dict().items()},
                head_mode='joint_mlp', optimizer=optimizers[arm].state_dict(), arm=arm, step=step, method=METHOD,
                source_checkpoint=metadata['checkpoint'], source_component='ema.module',
                initialization=metadata, metrics=results[arm], original_detector_frozen=True),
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
                    or metadata['head_parameters'] != HEAD_PARAMETERS or metadata['lr'] != LR
                    or metadata['auxiliary_weights'] != WEIGHTS or metadata['attempted_steps'] != STEPS
                    or not report['ranking_signal_observed'] or (output/'training_started.json').exists()):
                raise ValueError('Training requires this experiment\'s passed preflight and fresh output')
    torch.distributed.barrier()
    cfg, models, heads, captures, criterion, frozen, metadata = build_pair(args, device)
    val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    val_loader.generator = torch.Generator().manual_seed(100000+rank)
    attempts = 2 if args.phase == 'preflight' else STEPS
    with ExitStack() as stack:
        for capture in captures.values():
            stack.enter_context(capture)
        if args.phase == 'preflight':
            initial_check = initial_prediction_check(models, heads, captures, val_loader, device)
            initial = {arm: evaluate_arm(cfg, models[arm], heads[arm], criterion, val_loader, device, arm) for arm in ARMS}
            if any(case['metrics12'] != metadata['expected_metrics'] for case in initial.values()):
                raise RuntimeError('Initial paired heads must exactly reproduce all twelve source metrics')
            if rank == 0:
                write_json(output/'initial_evaluation.json', dict(cases=initial, source_metrics_exact=True, **initial_check))
                write_json(output/'settings.json', metadata)
                write_json(output/'source.json', dict(source=str(ROOT), entry=str(Path(__file__).resolve()),
                    module=str(ROOT/'tools/c_independent_missed_ranking.py'), config=metadata['config'],
                    checkpoint=metadata['checkpoint'], reference=str(args.reference.resolve())))
        parallel = {arm: torch.nn.parallel.DistributedDataParallel(heads[arm], device_ids=[device.index],
                    broadcast_buffers=False) for arm in ARMS}
        optimizers = {arm: torch.optim.AdamW(heads[arm].parameters(), lr=LR,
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
            rows = train_batch(models, heads, captures, parallel, criterion, optimizers,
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
                evaluations[str(step+1)] = save_evaluation(cfg, models, heads, criterion,
                    optimizers, val_loader, device, output, step+1, metadata)
        if args.phase == 'preflight' and not signal_steps:
            raise RuntimeError('Two-step preflight did not observe a global qualified ranking pair')
        for arm in ARMS:
            check_frozen_state(models[arm], frozen[arm])
        check_trainable(models, heads)
        gathered = dist_utils.all_gather(dict(rank=rank, successful_updates=attempts, skipped_updates=0,
            original_parameters_and_all_buffers_exact=True, records=checks, input_trace=traces))
        disabled = {}
        if args.phase == 'train':
            for arm in ARMS:
                heads[arm].enabled = False
                disabled[arm] = evaluate_arm(cfg, models[arm], heads[arm], criterion, val_loader, device, arm)
                if disabled[arm]['metrics12'] != metadata['expected_metrics']:
                    raise RuntimeError(f'{arm}: independent head OFF must exactly restore all source metrics')
                check_frozen_state(models[arm], frozen[arm])
                heads[arm].enabled = True
            if rank == 0:
                write_json(output/'off_evaluation.json', dict(cases=disabled, source_metrics_exact=True))
        if rank == 0:
            summary = dict(passed=True, phase=args.phase, initialization=metadata, ranks=gathered,
                successful_updates=attempts, skipped_updates=0, frozen_state_exact=True,
                ranking_signal_observed=signal_steps > 0, ranking_signal_steps=signal_steps,
                preflight_updates_discarded=args.phase == 'preflight', elapsed_seconds=time.monotonic()-start)
            write_json(output/f'{args.phase}.json', summary)
            if args.phase == 'train':
                write_json(output/'final_comparison.json', dict(summary, evaluations=evaluations,
                    off=disabled, off_metrics_exact=True))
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
            os._exit(1)
        raise


if __name__ == '__main__':
    main()
