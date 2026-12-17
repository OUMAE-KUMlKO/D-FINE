#!/usr/bin/env python3
"""Frozen-detector pair: original pool proxy VFL versus protected actual-swap feedback."""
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
from tools.c_actual_swap_feedback import (
    plan_independent_local_probe, build_actual_swap_feedback, actual_swap_ranking_loss,
)
from tools.c_independent_missed_ranking import (
    install_independent_missed_head, IndependentMissedCapture, independent_proxy_logits,
)
from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext
from tools import train_c_independent_missed_ranking_pair as independent
from tools.train_c_local_selection_gradient_pair import suspended
from tools.train_c_quality_rank_head import (
    build_model, evaluate_model, snapshot_frozen_state, check_frozen_state, write_json,
)
from tools.train_g5_cache_adaptation_pair import capture_torch_rng, restore_torch_rng, same_torch_rng

METHOD = 'frozen_c_independent_pool_proxy_vfl_vs_protected_actual_swap_feedback'
ARMS = ('control', 'feedback')
STEPS, DATA_EPOCH, PARAMETERS = 200, 85, 9281
LR = 1e-3
detector_forward = independent.detector_forward


def check_trainable(models, heads):
    independent.check_trainable(dict(control=models['control'], ranking=models['feedback']),
                               dict(control=heads['control'], ranking=heads['feedback']))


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
    models = dict(control=model, feedback=copy.deepcopy(model))
    if any(not torch.equal(value, models['feedback'].state_dict()[name]) for name, value in model.state_dict().items()):
        raise RuntimeError('Original paired detectors differ')
    frozen = {arm: snapshot_frozen_state(current) for arm, current in models.items()}
    heads, captures, swaps = {}, {}, {}
    torch.manual_seed(0)
    for arm in ARMS:
        current = models[arm].to(device).eval()
        heads[arm] = install_independent_missed_head(current).float().eval()
        if heads[arm].mode != 'joint_mlp' or sum(p.numel() for p in heads[arm].parameters()) != PARAMETERS:
            raise RuntimeError('Expected existing joint_mlp9,281 head')
        captures[arm], swaps[arm] = IndependentMissedCapture(current), QualifiedSwapContext(current)
    heads['feedback'].load_state_dict(heads['control'].state_dict(), strict=True)
    if any(torch.count_nonzero(p) for p in heads['control'].projection[-1].parameters()):
        raise RuntimeError('Head readout must start at exact zero')
    criterion = cfg.criterion.to(device).eval()
    if (criterion.boxes_weight_format is not None or criterion.alpha != .75 or criterion.gamma != 2.
            or 'vfl' not in criterion.losses or criterion.weight_dict.get('loss_vfl') != 1.
            or criterion.weight_dict.get('loss_ddf', 0.) != 0.):
        raise ValueError('Expected original pool VFL protocol and DDFoff')
    metadata.update(method=METHOD, seed=0, data_epoch=DATA_EPOCH, attempted_steps=STEPS,
        arms=dict(control='original full-pool proxy VFL only',
                  feedback='actual-swap label pair softplus only; no pool VFL'),
        head_parameters=PARAMETERS, new_parameters=PARAMETERS, head_mode='joint_mlp',
        paired_initialization_exact=True, readout_initialization='zero',
        original_detector_and_c_frozen=True, original_batchnorm_frozen=True,
        inputs='first-forward detached original Cmax, fused32 and encoder memory256',
        actual_selection='original Cmax plus independent scalar residual',
        original_c_class_logits_boxes_memory_and_evidence_unchanged=True,
        pair_rule='actual score cutoff300; unselected same original-C-class maximum coarseIoU, requireIoU>0',
        gt_free_pair_selection=True, pair_ties='actual stable selection-score order',
        label_objective='per-image actual set assignment focal classification2 + L1*5 + GIoU*2, divided by GT count clamped1',
        label_classification='one-hot sigmoid focal alpha.25 gamma2, consistent with original matcher; no VFL IoU soft target',
        feedback='cost delta below-1e-6 favors in, above1e-6 favors out; otherwise tie; any lost originally covered GT atIoU.5/.75 forces out',
        coverage='all GT, actual GPU Top300 class predictions with per-class100 cap; no extra own-slot GT confirmation',
        feedback_loss='softplus(-label*(score_in-score_out)); detached actual-swap labels only',
        feedback_normalization='all-rank mean nonzero-label count clamped1',
        control_normalization='all-rank mean GT count clamped1; original pool Hungarian, alpha.75 gamma2 VFL',
        global_no_label_behavior='feedback consumes zero DDP backward but skips optimizer; control still updates',
        training_forward_count=2, additional_full_forward_per_training_batch=1,
        training_sampling='both arms execute a second normal full detector forward with the forced candidate tuple',
        additional_sampling_per_inference=False, decoder_backward=False, straight_through_estimator=False,
        first_forward_snapshot='all training scores, proxy logits and head inputs retained before the second forward',
        original_q_g5_modules_and_detach_rules_preserved=True,
        gradient_inspection='live scalar scores and head parameters; no autograd through either detector forward',
        optimizer='AdamW', lr=LR, weight_decay=0., clip_grad_norm=1., dtype='float32',
        train_batch_size=16, val_batch_size=32, image_size=[640, 640], candidate_pool=1200,
        num_queries=300, g5_layers=6, ddf_weight=0., new_ema=False,
        initialization_component='ema.module', preflight_steps=2, preflight_updates_discarded=True,
        evaluation_steps=[100, 200], inference_evaluation='no capture or swap hooks, learned scalar head enabled',
        head_off='disable learned head after removing all experiment hooks; original source12 metrics exact',
        checkpoint_payload='head and optimizer plus original source reference',
        interpretation='New actual-exchange supervision, not STE or final-quality regression. Different objectives and normalizers are not comparable by loss magnitude.',
        further_confirmation_rule='consistent positive AP/APs at100/200 versus source and control; approximately+0.15AP/+0.10APs versus source')
    check_trainable(models, heads)
    return cfg, models, heads, captures, swaps, criterion, frozen, metadata


def snapshot_first_forward(capture, output):
    return dict(pool=dict(capture.pool), inputs=tuple(capture.inputs()),
                raw_evidence=capture.raw_evidence, native=independent.capture_native(capture), output=output)


def require_normal_selection(swaps):
    if any(context.selected_override is not None for context in swaps.values()):
        raise RuntimeError('A forced selection leaked outside the second training forward')


def probe_forward(model, capture, swap, images, first, override, inspect):
    if swap.selected_override is not None:
        raise RuntimeError('A previous forced selection was not cleared')
    swap.selected_override = override
    try:
        with torch.no_grad():
            output, execution = detector_forward(model, images, inspect=inspect)
        for key in ('ids', 'boxes', 'base_logits', 'logits', 'memory', 'coarse_unact',
                    'selection_scores', 'selected_local', 'selected_boundary_evidence'):
            if not torch.equal(swap.original_pool[key], first['pool'][key]):
                raise RuntimeError(f'Second forward changed original C {key}')
        if not torch.equal(swap.raw_evidence, first['raw_evidence']):
            raise RuntimeError('Second forward changed original raw boundary evidence')
        independent.check_native_exact(first['native'], capture)
        if not torch.equal(capture.pool['selected_local'], override):
            raise RuntimeError('Probe did not use the planned candidate identities')
        if any(output[key].requires_grad for key in ('pred_logits', 'pred_boxes')):
            raise RuntimeError('Actual exchange feedback must not backpropagate through the detector')
        return output, dict(second_forward_original_pool_and_evidence_exact=True, probe_execution=execution)
    finally:
        swap.selected_override = None


def shadow_from_first(parallel, first):
    if any(value.requires_grad for value in first['inputs']):
        raise RuntimeError('First-forward scoring inputs must remain detached')
    scores = parallel(*first['inputs'])
    proxy = independent_proxy_logits(first['pool']['logits'], scores)
    actual = first['pool']['selection_scores']
    errors = dict(actual_shadow_score_max_abs_error=float((scores.detach()-actual).abs().max()),
                  proxy_max_vs_actual_score_max_abs_error=float((proxy.detach().amax(-1)-actual).abs().max()))
    if any(value > 1e-6 for value in errors.values()):
        raise RuntimeError('First-forward shadow scores/proxy maxima differ from actual selection scores')
    return scores, proxy, errors


def feedback_statistics(feedback, images):
    labels, pairs = feedback['labels'], feedback['pairs']
    batch = pairs['batch_indices']
    local = dict(pairs=int(labels.numel()), favor_in=int((labels > 0).sum()),
                 favor_out=int((labels < 0).sum()), ties=int((labels == 0).sum()),
                 effective_labels=int((labels != 0).sum()),
                 guard_overrides=int(feedback['guard_override'][batch].sum()),
                 guard_rejected_cost_improvement=int(feedback['guard_rejected_cost_improvement'][batch].sum()))
    for column, threshold in enumerate(('0.5', '0.75')):
        for key in ('gain', 'loss'):
            local[f'coverage_{key}_iou{threshold}'] = int(feedback['coverage'][key][batch, column].sum())
    values = images.new_tensor(list(local.values()), dtype=torch.int64)
    torch.distributed.all_reduce(values)
    return local, dict(zip(local, (int(value) for value in values)))


def apply_updates(optimizers, active):
    for arm, optimizer in optimizers.items():
        if active[arm]:
            optimizer.step()


def train_batch(models, heads, captures, swaps, parallel, criterion, optimizers,
                images, targets, step, updates, inspect):
    require_normal_selection(swaps)
    normalizer = images.new_tensor(sum(len(target['labels']) for target in targets))
    torch.distributed.all_reduce(normalizer)
    normalizer = float((normalizer/dist_utils.get_world_size()).clamp_min(1))
    rng = capture_torch_rng()
    rows, active, first_native, initial_output, initial_probe = {}, {}, None, None, None
    for arm in ARMS:
        if arm == 'feedback':
            restore_torch_rng(rng)
        optimizers[arm].zero_grad(set_to_none=True)
        output, execution = detector_forward(models[arm], images, inspect)
        first = snapshot_first_forward(captures[arm], output)
        pool = first['pool']
        if pool['logits'].shape[1:] != (1200, 10):
            raise RuntimeError('Expected the full VisDrone1200 candidate pool')
        if any(first['output'][key].requires_grad for key in ('pred_logits', 'pred_boxes')):
            raise RuntimeError('First detector forward must have no gradient graph')
        if first_native is None:
            first_native = first['native']
            initial_output = first['output']
        else:
            independent.check_native_exact(first_native, captures[arm])
            if step == 0 and any(not torch.equal(initial_output[key], output[key])
                                 for key in ('pred_logits', 'pred_boxes')):
                raise RuntimeError('Initial first-forward predictions differ between paired heads')
        override, pairs = plan_independent_local_probe(pool)
        probe, probe_checks = probe_forward(models[arm], captures[arm], swaps[arm], images,
                                             first, override, inspect)
        if initial_probe is None:
            initial_probe = probe
        elif step == 0 and any(not torch.equal(initial_probe[key], probe[key])
                              for key in ('pred_logits', 'pred_boxes')):
            raise RuntimeError('Initial paired forced-swap predictions differ')
        feedback = build_actual_swap_feedback(first['output'], probe, targets, pairs, criterion.matcher)
        if feedback['labels'].requires_grad or feedback['labels'].numel() != pairs['batch_indices'].numel():
            raise RuntimeError('Feedback must provide one detached label per actual pair')
        if any(not bool(torch.isfinite(value).all()) for value in
               (feedback['delta'], feedback['cost_original']['total'], feedback['cost_swap']['total'])):
            raise RuntimeError('Nonfinite actual-exchange costs cannot define feedback labels')
        local_stats, global_stats = feedback_statistics(feedback, images)
        active[arm] = arm == 'control' or global_stats['effective_labels'] > 0
        pair_normalizer = max(global_stats['effective_labels']/dist_utils.get_world_size(), 1.)
        scores, proxy, errors = shadow_from_first(parallel[arm], first)
        if arm == 'control':
            actual = dict(pred_logits=pool['logits'], pred_boxes=pool['boxes'])
            with torch.no_grad():
                indices = criterion.matcher(actual, targets)['indices']
                loss_meta = criterion.get_loss_meta_info('vfl', actual, targets, indices)
            loss = criterion.loss_labels_vfl(dict(actual, pred_logits=proxy), targets, indices,
                normalizer, **loss_meta)['loss_vfl'] * criterion.weight_dict['loss_vfl']
        else:
            loss = actual_swap_ranking_loss(scores, pairs, feedback['labels'], pair_normalizer)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('Nonfinite training objective')
        inspection = None
        if inspect:
            gradient = torch.autograd.grad(loss, scores, retain_graph=True)[0].detach()
            if not bool(torch.isfinite(gradient).all()):
                raise RuntimeError('Nonfinite live score gradient')
            if arm == 'feedback' and not local_stats['effective_labels'] and float(gradient.abs().max()) != 0.:
                raise RuntimeError('No local labels must produce zero local feedback gradient')
            square_norm = gradient.square().sum()
            torch.distributed.all_reduce(square_norm)
            if active[arm] and not float(square_norm) > 0:
                raise RuntimeError('Effective supervision must provide a nonzero global score gradient')
            inspection = dict(scope='first-forward live scalar selection scores',
                local_norm=float(gradient.norm()), global_norm=float(square_norm.sqrt()),
                no_decoder_backward=True)
        # Always consume the DDP graph, even when feedback has no global labels.
        loss.backward()
        if active[arm]:
            gradient, gradient_report = independent.head_gradient_report(heads[arm], updates[arm])
        else:
            if any(parameter.grad is None for parameter in heads[arm].parameters()):
                raise RuntimeError('Empty feedback requires a zero graph through every head parameter')
            gradient = torch.cat([parameter.grad.flatten() for parameter in heads[arm].parameters()])
            if not bool(torch.isfinite(gradient).all()) or float(gradient.abs().max()) != 0.:
                raise RuntimeError('Empty global feedback must have exactly zero parameter gradients')
            gradient_report = dict(input_projection_gradient_norm=0., readout_gradient_norm=0.)
        sync_error = None
        if inspect:
            average = gradient.clone()
            torch.distributed.all_reduce(average)
            average.div_(dist_utils.get_world_size())
            sync_error = float((gradient-average).abs().max())
            if not torch.allclose(gradient, average, atol=1e-7, rtol=1e-5):
                raise RuntimeError('Independent head gradients are not synchronized')
            check_trainable(models, heads)
        norm = float(torch.nn.utils.clip_grad_norm_(heads[arm].parameters(), 1.))
        if not math.isfinite(norm):
            raise RuntimeError('Nonfinite FP32 head gradient norm')
        average_loss = loss.detach().clone()
        torch.distributed.all_reduce(average_loss)
        average_loss.div_(dist_utils.get_world_size())
        residual = scores.detach()-pool['logits'].amax(-1)
        batch = pairs['batch_indices']
        rows[arm] = dict(loss=float(loss.detach()), global_mean_loss=float(average_loss),
            objective='pool_proxy_vfl' if arm == 'control' else 'actual_swap_feedback_pair_softplus_only',
            gt_normalizer=normalizer, pair_normalizer=pair_normalizer,
            local_feedback=local_stats, global_feedback=global_stats,
            local_pair_cost_delta=feedback['delta'][batch].tolist(),
            optimizer_updated=active[arm], skip_reason=None if active[arm] else 'global_zero_effective_labels',
            selection_score_gradient=inspection, combined_head_parameter_gradient_norm=float(gradient.norm()),
            preclip_norm=norm, gradient_sync_max_abs=sync_error,
            residual_abs_mean=float(residual.abs().mean()), residual_abs_max=float(residual.abs().max()),
            first_forward_inputs_used_for_shadow=True, training_forward_count=2, override_cleared=True,
            execution=execution, **probe_checks, **errors, **gradient_report)
        after = capture_torch_rng()
        if arm == 'control':
            first_after = after
        elif not same_torch_rng(first_after, after):
            raise RuntimeError('Paired two-forward execution consumed different RNG trajectories')
    require_normal_selection(swaps)
    apply_updates(optimizers, active)
    return rows


def save_evaluation(cfg, models, heads, criterion, optimizers, loader, device, output, step, metadata, updates, skipped):
    cases = {arm: evaluate_model(cfg, model, criterion, loader, device, DATA_EPOCH) for arm, model in models.items()}
    comparison = dict(step=step, cases=cases, successful_updates=dict(updates), skipped_updates=dict(skipped),
        ordinary_inference_without_probe_or_capture=True,
        feedback_minus_control_points=[100*(a-b) for a, b in zip(cases['feedback']['metrics12'], cases['control']['metrics12'])],
        delta_initial_points={arm: [100*(a-b) for a, b in zip(cases[arm]['metrics12'], metadata['expected_metrics'])] for arm in ARMS})
    if dist_utils.is_main_process():
        write_json(output/f'comparison_step_{step:03d}.json', comparison)
        for arm in ARMS:
            torch.save(dict(head={key: value.detach().cpu() for key, value in heads[arm].state_dict().items()},
                head_mode='joint_mlp', optimizer=optimizers[arm].state_dict(), arm=arm, step=step, method=METHOD,
                successful_updates=updates[arm], skipped_updates=skipped[arm],
                source_checkpoint=metadata['checkpoint'], source_component='ema.module',
                initialization=metadata, metrics=cases[arm]), output/f'{arm}_step_{step:03d}.pth')
        print(json.dumps(dict(step=step, feedback_minus_control_points=comparison['feedback_minus_control_points'],
                              successful_updates=updates)), flush=True)
    torch.distributed.barrier()
    return comparison


def run(args):
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected one complete eight-GPU node')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    output = args.output.resolve()
    if rank == 0:
        if args.phase == 'preflight':
            output.mkdir(parents=True, exist_ok=False)
        else:
            prior = json.loads((output/'preflight.json').read_text())
            metadata = prior['initialization']
            if (not prior['passed'] or len(prior['ranks']) != 8 or metadata['method'] != METHOD
                    or metadata['checkpoint'] != str(args.checkpoint.resolve())
                    or metadata['config'] != str(args.config.resolve())
                    or metadata['head_parameters'] != PARAMETERS or metadata['lr'] != LR
                    or metadata['attempted_steps'] != STEPS or prior['attempted_steps'] != 2
                    or (output/'training_started.json').exists()):
                raise ValueError('Training requires this experiment passed preflight and fresh output')
    torch.distributed.barrier()
    cfg, models, heads, captures, swaps, criterion, frozen, metadata = build_pair(args, device)
    val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    val_loader.generator = torch.Generator().manual_seed(100000+rank)
    if args.phase == 'preflight':
        initial = {arm: evaluate_model(cfg, models[arm], criterion, val_loader, device, DATA_EPOCH) for arm in ARMS}
        if any(case['metrics12'] != metadata['expected_metrics'] for case in initial.values()):
            raise RuntimeError('Zero heads must exactly reproduce all twelve source metrics')
        with ExitStack() as stack:
            for capture in captures.values():
                stack.enter_context(capture)
            onoff = independent.initial_prediction_check(
                dict(control=models['control'], ranking=models['feedback']),
                dict(control=heads['control'], ranking=heads['feedback']),
                dict(control=captures['control'], ranking=captures['feedback']), val_loader, device)
        onoff['arms']['feedback'] = onoff['arms'].pop('ranking')
        if rank == 0:
            write_json(output/'initial_evaluation.json', dict(cases=initial, source_metrics_exact=True, **onoff))
            write_json(output/'settings.json', metadata)
            write_json(output/'source.json', dict(source=str(ROOT), entry=str(Path(__file__).resolve()),
                module=str(ROOT/'tools/c_actual_swap_feedback.py'), config=metadata['config'],
                checkpoint=metadata['checkpoint'], reference=str(args.reference.resolve())))
    parallel = {arm: torch.nn.parallel.DistributedDataParallel(heads[arm], device_ids=[device.index],
                broadcast_buffers=False) for arm in ARMS}
    optimizers = {arm: torch.optim.AdamW(heads[arm].parameters(), lr=LR, weight_decay=0., betas=(.9, .999)) for arm in ARMS}
    train_loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
    train_loader.generator = torch.Generator().manual_seed(rank)
    train_loader.sampler.seed = 0
    train_loader.set_epoch(DATA_EPOCH)
    train_loader.sampler.set_epoch(DATA_EPOCH)
    if len(train_loader) != 404 or train_loader.batch_size != 2:
        raise ValueError('Expected404 batches and global batch16')
    dist_utils.setup_seed(rank)
    iterator = iter(train_loader)
    attempts = 2 if args.phase == 'preflight' else STEPS
    traces, checks, evaluations = [], [], {}
    updates, skipped = {arm: 0 for arm in ARMS}, {arm: 0 for arm in ARMS}
    start = time.monotonic()
    contexts = {f'capture_{arm}': captures[arm] for arm in ARMS}
    contexts.update({f'swap_{arm}': swaps[arm] for arm in ARMS})
    if rank == 0 and args.phase == 'train':
        write_json(output/'training_started.json', metadata)
    with ExitStack() as stack:
        for context in contexts.values():
            stack.enter_context(context)
        for step in range(attempts):
            images, targets = next(iterator)
            if tuple(images.shape[-2:]) != (640, 640):
                raise RuntimeError('Expected fixed640 training inputs')
            traces.append([int(target['image_id']) for target in targets])
            images = images.to(device)
            targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                        for key, value in target.items()} for target in targets]
            rows = train_batch(models, heads, captures, swaps, parallel, criterion, optimizers,
                               images, targets, step, updates, inspect=args.phase == 'preflight')
            for arm in ARMS:
                updates[arm] += int(rows[arm]['optimizer_updated'])
                skipped[arm] += int(not rows[arm]['optimizer_updated'])
            row = dict(step=step+1, successful_updates=dict(updates), skipped_updates=dict(skipped),
                arms=rows, paired_torch_rng_exact=True, elapsed_seconds=time.monotonic()-start)
            if args.phase == 'preflight':
                checks.append(row)
            if rank == 0:
                with (output/f'{args.phase}_metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                if step == 0 or (step+1) % 20 == 0:
                    print(json.dumps(dict(phase=args.phase, step=step+1, successful_updates=updates,
                        skipped_updates=skipped, feedback_counts=rows['feedback']['global_feedback'])), flush=True)
            del images, targets
            if args.phase == 'train' and step+1 in (100, 200):
                require_normal_selection(swaps)
                with suspended(contexts):
                    evaluations[str(step+1)] = save_evaluation(cfg, models, heads, criterion, optimizers,
                        val_loader, device, output, step+1, metadata, updates, skipped)
    require_normal_selection(swaps)
    for arm in ARMS:
        check_frozen_state(models[arm], frozen[arm])
    check_trainable(models, heads)
    disabled = {}
    if args.phase == 'train':
        for arm in ARMS:
            heads[arm].enabled = False
            try:
                disabled[arm] = evaluate_model(cfg, models[arm], criterion, val_loader, device, DATA_EPOCH)
                if disabled[arm]['metrics12'] != metadata['expected_metrics']:
                    raise RuntimeError(f'{arm}: head OFF must exactly restore original12 metrics')
            finally:
                heads[arm].enabled = True
            check_frozen_state(models[arm], frozen[arm])
        if rank == 0:
            write_json(output/'off_evaluation.json', dict(cases=disabled, source_metrics_exact=True))
    gathered = dist_utils.all_gather(dict(rank=rank, successful_updates=dict(updates), skipped_updates=dict(skipped),
        original_parameters_and_all_buffers_exact=True, records=checks, input_trace=traces))
    if rank == 0:
        summary = dict(passed=True, phase=args.phase, initialization=metadata, ranks=gathered,
            attempted_steps=attempts, successful_updates=updates, skipped_updates=skipped,
            frozen_original_state_exact=True, preflight_updates_discarded=args.phase == 'preflight',
            elapsed_seconds=time.monotonic()-start)
        write_json(output/f'{args.phase}.json', summary)
        if args.phase == 'train':
            write_json(output/'final_comparison.json', dict(summary, evaluations=evaluations, off=disabled, off_metrics_exact=True))
        print(json.dumps(dict(phase=args.phase, passed=True, successful_updates=updates, skipped_updates=skipped)), flush=True)
    dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--phase', choices=('preflight', 'train'), required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == '__main__':
    main()
