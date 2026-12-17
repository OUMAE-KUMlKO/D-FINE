#!/usr/bin/env python3
"""Independent-head pair: one blind candidate probe per image versus decoder-confirmed probes."""
import argparse
from contextlib import ExitStack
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
from tools.c_confirmed_missed_ranking import plan_single_probe, confirm_probe_pairs, QualifiedSwapContext
from tools.c_independent_missed_ranking import independent_proxy_logits
from tools.c_qualified_missed_ranking import qualified_missed_ranking_loss
from tools import train_c_independent_missed_ranking_pair as independent
from tools.train_c_quality_rank_head import check_frozen_state, write_json
from tools.train_g5_cache_adaptation_pair import capture_torch_rng, restore_torch_rng, same_torch_rng

detector_forward = independent.detector_forward
METHOD = 'independent_single_probe_blind_vs_decoder_confirmed_missed_ranking'
ARMS = ('blind', 'confirmed')
STEPS, PREFLIGHT_STEPS, DATA_EPOCH, HEAD_PARAMETERS = 200, 4, 85, 9281
LR, RANK_WEIGHT = 1e-3, .1
PROBE_STAT_KEYS = ('proposed_pairs', 'own_geometry_pass', 'own_budget_pass', 'own_detection_pass',
                   'images_with_old_gt_loss', 'old_gt_lost', 'own_pass_but_old_loss', 'confirmed_pairs')


def independent_names(values):
    return dict(control=values['blind'], ranking=values['confirmed'])


def build_pair(args, device):
    cfg, old_models, old_heads, old_captures, criterion, old_frozen, metadata = independent.build_pair(args, device)
    models, heads, captures, frozen = (
        dict(blind=values['control'], confirmed=values['ranking'])
        for values in (old_models, old_heads, old_captures, old_frozen))
    swaps = {arm: QualifiedSwapContext(models[arm]) for arm in ARMS}
    metadata.pop('prior_24966_comparison', None)
    metadata.pop('additional_image_sampling', None)
    metadata.update(method=METHOD, arms=dict(blind='all planned single-probe pairs',
        confirmed='only own-slot success with no loss of any originally covered GT in that image'),
        auxiliary_weights={arm: RANK_WEIGHT for arm in ARMS}, preflight_steps=PREFLIGHT_STEPS,
        training_forward_count=2, additional_full_forward_per_training_batch=1,
        additional_sampling_per_inference=False,
        training_sampling='both arms run a second full no_grad detector forward, including its normal image sampling',
        inference_structure='same independent joint_mlp9281; no probe, GT or override at inference',
        intervention='training-only candidate insertion; ordinary scalar selection-head inference',
        positive='highest actual selection score among original-C-qualified unselected missed positives; at most one per image',
        negative='lowest actual selection score among legal selected negatives',
        confirmation='the inserted slot itself has IoU>=0.5 and GT class in native Top300/perclass100; no original covered GT is lost',
        supervision='both arms full proxy VFL plus0.1 ranking; blind uses planned pairs, confirmed uses filtered pairs',
        first_forward_cache='VFL, matching, head inputs, actual scores and ranking candidates all retained from the first forward',
        selected_override='second forward only; cleared in finally before any update, next batch or evaluation',
        pair_normalization='each arm all-rank mean used-pair count clamped to one; filtering changes count, normalization and effective loss strength',
        probe_statistics='global batch counts; pass/failure conditions may overlap; old_gt_lost counts GTs, not images',
        logit_gradient_inspection='preflight stops at first-forward proxy logits; one combined head-parameter backward',
        prior_24969_comparison='single pair per image and an extra training forward differ from24969; blind/confirmed are the new pair',
        no_signal_preflight='four fixed steps; report no confirmed signal and skip fresh200 without changing data or seed',
        further_confirmation_rule='consistent positive AP/APs at100/200 versus source and blind; approximately+0.15AP/+0.10APs versus source')
    return cfg, models, heads, captures, swaps, criterion, frozen, metadata


def check_trainable(models, heads):
    independent.check_trainable(independent_names(models), independent_names(heads))


def require_normal_selection(swaps):
    if any(context.selected_override is not None for context in swaps.values()):
        raise RuntimeError('Candidate overrides must be cleared outside the training probe forward')


def snapshot_first_forward(capture, output):
    return dict(pool=capture.pool, inputs=capture.inputs(), raw_evidence=capture.raw_evidence,
                native=independent.capture_native(capture), output=output)


def probe_forward(model, capture, swap, images, first, override, inspect):
    if swap.selected_override is not None:
        raise RuntimeError('A previous candidate override leaked into the next probe')
    swap.selected_override = override
    try:
        with torch.no_grad():
            output, execution = detector_forward(model, images, inspect=inspect)
        for key in ('ids', 'boxes', 'base_logits', 'logits', 'memory', 'coarse_unact',
                    'selection_scores', 'selected_local'):
            if not torch.equal(swap.original_pool[key], first['pool'][key]):
                raise RuntimeError(f'Second forward changed original C {key} before the override')
        if not torch.equal(swap.raw_evidence, first['raw_evidence']):
            raise RuntimeError('Second forward changed original raw boundary evidence')
        independent.check_native_exact(first['native'], capture)
        if not torch.equal(capture.pool['selected_local'], override):
            raise RuntimeError('Probe did not use the planned candidate identities')
        return output, dict(second_forward_original_pool_and_evidence_exact=True, probe_execution=execution)
    finally:
        swap.selected_override = None


def shadow_from_first(parallel, first):
    if any(value.requires_grad for value in first['inputs']):
        raise RuntimeError('Saved first-forward scoring inputs must be detached')
    scores = parallel(*first['inputs'])
    proxy = independent_proxy_logits(first['pool']['logits'], scores)
    actual = first['pool']['selection_scores']
    errors = dict(actual_shadow_score_max_abs_error=float((scores.detach()-actual).abs().max()),
                  proxy_max_vs_actual_score_max_abs_error=float((proxy.detach().amax(-1)-actual).abs().max()))
    if any(value > 1e-6 for value in errors.values()):
        raise RuntimeError('First-forward shadow scores/proxy maxima differ from actual selection scores')
    return scores, proxy, errors


def global_probe_statistics(stats, images):
    values = images.new_tensor([stats[key] for key in PROBE_STAT_KEYS], dtype=torch.int64)
    torch.distributed.all_reduce(values)
    result = dict(zip(PROBE_STAT_KEYS, (int(value) for value in values)))
    result.update(own_geometry_fail=result['proposed_pairs']-result['own_geometry_pass'],
                  own_budget_fail=result['proposed_pairs']-result['own_budget_pass'],
                  own_detection_fail=result['proposed_pairs']-result['own_detection_pass'],
                  unconfirmed_pairs=result['proposed_pairs']-result['confirmed_pairs'])
    return result


def train_batch(models, heads, captures, swaps, parallel, criterion, optimizers, images, targets, step, inspect):
    require_normal_selection(swaps)
    normalizer = images.new_tensor(sum(len(target['labels']) for target in targets))
    torch.distributed.all_reduce(normalizer)
    normalizer = float((normalizer/dist_utils.get_world_size()).clamp(min=1))
    rng = capture_torch_rng()
    rows, first_native = {}, None
    for arm in ARMS:
        if arm == 'confirmed':
            restore_torch_rng(rng)
        optimizers[arm].zero_grad(set_to_none=True)
        output, execution = detector_forward(models[arm], images, inspect=inspect)
        first = snapshot_first_forward(captures[arm], output)
        pool = first['pool']
        if pool['logits'].shape[:2] != (images.shape[0], 1200):
            raise RuntimeError('Original C pool1200 is required')
        if first_native is None:
            first_native = first['native']
        else:
            independent.check_native_exact(first_native, captures[arm])
        actual = dict(pred_logits=pool['logits'], pred_boxes=pool['boxes'])
        with torch.no_grad():
            indices = criterion.matcher(actual, targets)['indices']
            loss_meta = criterion.get_loss_meta_info('vfl', actual, targets, indices)
            override, planned = plan_single_probe(pool, first['output'], targets, indices)
        probe, probe_checks = probe_forward(models[arm], captures[arm], swaps[arm], images, first,
                                            override, inspect=inspect)
        filtered, local_stats = confirm_probe_pairs(first['output'], probe, targets, planned)
        if (local_stats['proposed_pairs'] != planned['batch_indices'].numel()
                or local_stats['confirmed_pairs'] != filtered['batch_indices'].numel()):
            raise RuntimeError('Probe statistics and actual pair identities disagree')
        global_stats = global_probe_statistics(local_stats, images)
        pairs = planned if arm == 'blind' else filtered
        global_pairs = global_stats['proposed_pairs' if arm == 'blind' else 'confirmed_pairs']
        pair_normalizer = max(global_pairs/dist_utils.get_world_size(), 1.)
        scores, proxy, errors = shadow_from_first(parallel[arm], first)
        vfl = criterion.loss_labels_vfl(dict(actual, pred_logits=proxy), targets,
            indices, normalizer, **loss_meta)['loss_vfl'] * criterion.weight_dict['loss_vfl']
        auxiliary = qualified_missed_ranking_loss(proxy, pairs, pair_normalizer)
        loss = vfl + RANK_WEIGHT*auxiliary
        if any(not bool(torch.isfinite(value)) for value in (vfl, auxiliary, loss)):
            raise RuntimeError('Nonfinite first-forward proxy VFL or ranking loss')
        inspection = independent.ranking_logit_gradient(auxiliary, proxy, pairs) if inspect else None
        if inspect:
            squared_norm = images.new_tensor(inspection['norm']**2)
            torch.distributed.all_reduce(squared_norm)
            inspection['global_norm'] = float(squared_norm.sqrt())
            inspection['weighted_global_norm'] = RANK_WEIGHT*inspection['global_norm']
        loss.backward()
        gradients, gradient_report = independent.head_gradient_report(heads[arm], step)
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
        residual = scores.detach()-pool['logits'].amax(-1)
        rows[arm] = dict(loss=float(loss.detach()), vfl=float(vfl.detach()), ranking_loss=float(auxiliary.detach()),
            weighted_ranking_loss=RANK_WEIGHT*float(auxiliary.detach()), global_mean_vfl=float(global_losses[0]),
            global_mean_ranking_loss=float(global_losses[1]), global_mean_total_loss=float(global_losses[2]),
            gt_normalizer=normalizer, local_used_pairs=pairs['batch_indices'].numel(), global_used_pairs=global_pairs,
            pair_normalizer=pair_normalizer, global_probe_stats=global_stats, local_probe_stats=local_stats,
            ranking_logit_gradient=inspection, preclip_norm=norm, gradient_sync_max_abs=sync_error,
            residual_abs_mean=float(residual.abs().mean()), residual_abs_max=float(residual.abs().max()),
            first_forward_inputs_used_for_shadow=True, training_forward_count=2, override_cleared=True,
            execution=execution, **probe_checks, **errors, **gradient_report)
        after = capture_torch_rng()
        if arm == 'blind':
            blind_after = after
        elif not same_torch_rng(blind_after, after):
            raise RuntimeError('Paired two-forward execution consumed different Torch RNG trajectories')
    if step == 0 and rows['blind']['vfl'] != rows['confirmed']['vfl']:
        raise RuntimeError('Initial paired proxy VFL must be identical')
    require_normal_selection(swaps)
    for optimizer in optimizers.values():
        optimizer.step()
    return rows


def save_evaluation(cfg, models, heads, swaps, criterion, optimizers, loader, device, output, step, metadata):
    require_normal_selection(swaps)
    cases = {arm: independent.evaluate_arm(cfg, models[arm], heads[arm], criterion, loader, device, arm) for arm in ARMS}
    comparison = dict(step=step, cases=cases, ordinary_inference_without_probe=True,
        confirmed_minus_blind_points=[100*(a-b) for a, b in zip(cases['confirmed']['metrics12'], cases['blind']['metrics12'])],
        delta_initial_points={arm: [100*(a-b) for a, b in zip(cases[arm]['metrics12'], metadata['expected_metrics'])]
                              for arm in ARMS})
    if dist_utils.is_main_process():
        write_json(output/f'comparison_step_{step:03d}.json', comparison)
        for arm in ARMS:
            torch.save(dict(head={key: value.detach().cpu() for key, value in heads[arm].state_dict().items()},
                head_mode='joint_mlp', optimizer=optimizers[arm].state_dict(), arm=arm, step=step, method=METHOD,
                source_checkpoint=metadata['checkpoint'], source_component='ema.module',
                initialization=metadata, metrics=cases[arm], original_detector_frozen=True),
                output/f'{arm}_step_{step:03d}.pth')
        print(json.dumps(dict(step=step, confirmed_minus_blind_points=comparison['confirmed_minus_blind_points'],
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
    proceed = [True]
    if rank == 0:
        if args.phase == 'preflight':
            output.mkdir(parents=True, exist_ok=False)
        else:
            report = json.loads((output/'preflight.json').read_text())
            metadata = report['initialization']
            if (not report['checks_passed'] or len(report['ranks']) != 8 or metadata['method'] != METHOD
                    or metadata['checkpoint'] != str(args.checkpoint.resolve())
                    or metadata['config'] != str(args.config.resolve())
                    or metadata['head_parameters'] != HEAD_PARAMETERS or metadata['lr'] != LR
                    or metadata['preflight_steps'] != PREFLIGHT_STEPS or metadata['attempted_steps'] != STEPS
                    or metadata['auxiliary_weights'] != {arm: RANK_WEIGHT for arm in ARMS}
                    or (output/'training_started.json').exists()):
                raise ValueError('Training requires this experiment\'s checked preflight and fresh output')
            proceed[0] = report['proceed_to_train']
            if not proceed[0]:
                write_json(output/'training_skipped.json', dict(status='skipped_no_confirmed_signal',
                    method=METHOD, reason='Four fixed preflight steps produced no confirmed nonzero ranking signal',
                    training_updates=0, data_or_seed_changed=False, preflight=str(output/'preflight.json')))
                print('No confirmed preflight signal; fresh200 training skipped without changing data or seed.', flush=True)
    torch.distributed.broadcast_object_list(proceed, src=0)
    if not proceed[0]:
        dist_utils.cleanup()
        return
    torch.distributed.barrier()
    cfg, models, heads, captures, swaps, criterion, frozen, metadata = build_pair(args, device)
    val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    val_loader.generator = torch.Generator().manual_seed(100000+rank)
    attempts = PREFLIGHT_STEPS if args.phase == 'preflight' else STEPS
    with ExitStack() as stack:
        for arm in ARMS:
            stack.enter_context(captures[arm])
            stack.enter_context(swaps[arm])
        if args.phase == 'preflight':
            initial_check = independent.initial_prediction_check(independent_names(models), independent_names(heads),
                independent_names(captures), val_loader, device)
            initial_check['arms'] = dict(blind=initial_check['arms']['control'], confirmed=initial_check['arms']['ranking'])
            require_normal_selection(swaps)
            initial = {arm: independent.evaluate_arm(cfg, models[arm], heads[arm], criterion, val_loader, device, arm)
                       for arm in ARMS}
            if any(case['metrics12'] != metadata['expected_metrics'] for case in initial.values()):
                raise RuntimeError('Initial paired heads must exactly reproduce all twelve source metrics')
            if rank == 0:
                write_json(output/'initial_evaluation.json', dict(cases=initial, source_metrics_exact=True, **initial_check))
                write_json(output/'settings.json', metadata)
                write_json(output/'source.json', dict(source=str(ROOT), entry=str(Path(__file__).resolve()),
                    module=str(ROOT/'tools/c_confirmed_missed_ranking.py'), config=metadata['config'],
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
            raise ValueError('Expected404 batches with global batch16')
        dist_utils.setup_seed(rank)
        iterator = iter(train_loader)
        traces, checks, evaluations = [], [], {}
        signal_steps = 0
        totals = {arm: {key: 0 for key in PROBE_STAT_KEYS} for arm in ARMS}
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
            rows = train_batch(models, heads, captures, swaps, parallel, criterion, optimizers,
                               images, targets, step, inspect=args.phase == 'preflight')
            signal = rows['confirmed']['global_used_pairs'] > 0
            if args.phase == 'preflight':
                signal = signal and rows['confirmed']['ranking_logit_gradient']['weighted_global_norm'] > 0
            signal_steps += int(signal)
            for arm in ARMS:
                for key in PROBE_STAT_KEYS:
                    totals[arm][key] += rows[arm]['global_probe_stats'][key]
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
                        used_pairs={arm: rows[arm]['global_used_pairs'] for arm in ARMS},
                        elapsed_seconds=row['elapsed_seconds'])), flush=True)
            del images, targets
            if args.phase == 'train' and step+1 in (100, 200):
                evaluations[str(step+1)] = save_evaluation(cfg, models, heads, swaps, criterion,
                    optimizers, val_loader, device, output, step+1, metadata)
        require_normal_selection(swaps)
        for arm in ARMS:
            check_frozen_state(models[arm], frozen[arm])
        check_trainable(models, heads)
        gathered = dist_utils.all_gather(dict(rank=rank, successful_updates=attempts, skipped_updates=0,
            original_parameters_and_all_buffers_exact=True, records=checks, input_trace=traces))
        disabled = {}
        if args.phase == 'train':
            for arm in ARMS:
                heads[arm].enabled = False
                disabled[arm] = independent.evaluate_arm(cfg, models[arm], heads[arm], criterion, val_loader, device, arm)
                if disabled[arm]['metrics12'] != metadata['expected_metrics']:
                    raise RuntimeError(f'{arm}: head OFF must restore all source metrics')
                check_frozen_state(models[arm], frozen[arm])
                heads[arm].enabled = True
            if rank == 0:
                write_json(output/'off_evaluation.json', dict(cases=disabled, source_metrics_exact=True))
        if rank == 0:
            no_signal = args.phase == 'preflight' and signal_steps == 0
            summary = dict(passed=not no_signal, checks_passed=True,
                status='no_confirmed_signal' if no_signal else 'passed', phase=args.phase,
                initialization=metadata, ranks=gathered, successful_updates=attempts, skipped_updates=0,
                frozen_state_exact=True, confirmed_signal_observed=signal_steps > 0,
                confirmed_signal_steps=signal_steps, probe_count_totals=totals,
                preflight_updates_discarded=args.phase == 'preflight', proceed_to_train=not no_signal,
                elapsed_seconds=time.monotonic()-start)
            write_json(output/f'{args.phase}.json', summary)
            if no_signal:
                write_json(output/'preflight_no_signal.json', dict(summary,
                    reason='No confirmed nonzero ranking signal in four fixed steps; fresh200 does not meet the predeclared confirmed-signal criterion',
                    data_or_seed_changed=False))
            if args.phase == 'train':
                write_json(output/'final_comparison.json', dict(summary, evaluations=evaluations,
                    off=disabled, off_metrics_exact=True, ordinary_inference_without_probe=True))
            print(json.dumps(dict(phase=args.phase, status=summary['status'], successful_updates=attempts,
                                  confirmed_signal_steps=signal_steps)), flush=True)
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
