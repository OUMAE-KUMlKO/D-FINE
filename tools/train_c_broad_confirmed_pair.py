#!/usr/bin/env python3
"""Fixed-teacher broad confirmation: proxy VFL versus proxy VFL plus scalar ranking."""
import argparse
from contextlib import contextmanager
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
from tools.c_broad_confirmed import build_broad_confirmed_pairs, confirmed_ranking_loss
from tools.c_broader_swap_oracle import plan_broader_swaps
from tools.c_independent_missed_ranking import IndependentMissedCapture, independent_proxy_logits
from tools.c_quality_rank_head import CQualityRankHead
from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext
from tools.train_c_independent_missed_ranking_pair import capture_native, check_native_exact, head_gradient_report
from tools.train_c_qualified_missed_ranking_pair import detector_forward
from tools.train_c_quality_rank_head import build_model, evaluate_model, snapshot_frozen_state, check_frozen_state, write_json
from tools.train_g5_cache_adaptation_pair import capture_torch_rng, restore_torch_rng, same_torch_rng

METHOD = 'fixed_teacher_broad_confirmed_scalar_ranking_pair'
ARMS = ('control', 'confirmed')
STEPS, SIGNAL_STEPS, PREFLIGHT_STEPS, DATA_EPOCH = 200, 16, 2, 85
HEAD_PARAMETERS, LR, RANK_WEIGHT = 9281, 1e-3, .1
SIGNAL_MIN_EXTRA = 5


@contextmanager
def attached_head(model, head, enabled=True):
    """Install only for native inference; always restore the head-free teacher."""
    frontend = model.frontend
    existed = hasattr(frontend, 'quality_rank_head')
    previous = getattr(frontend, 'quality_rank_head', None)
    was_enabled = head.enabled
    frontend.quality_rank_head = head
    head.enabled = enabled
    try:
        yield
    finally:
        head.enabled = was_enabled
        if existed:
            frontend.quality_rank_head = previous
        else:
            delattr(frontend, 'quality_rank_head')


def check_teacher(model, heads):
    if getattr(model.frontend, 'quality_rank_head', None) is not None:
        raise RuntimeError('Training teacher must not contain either learned head')
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise RuntimeError('All original teacher parameters must remain frozen and gradient-free')
    if any(m.training for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)):
        raise RuntimeError('Original BatchNorm statistics must remain frozen')
    identities = [{id(p) for p in heads[arm].parameters()} for arm in ARMS]
    if identities[0] & identities[1] or any(ids & {id(p) for p in model.parameters()} for ids in identities):
        raise RuntimeError('Heads must be independent external modules, not teacher parameters')


def build_head(frontend, device):
    return CQualityRankHead(frontend.evidence_dim, hidden_dim=frontend.hidden_dim,
        mode='joint_mlp', num_classes=frontend.num_classes).to(device).float().eval()


def build_pair(args, device):
    cfg, model, metadata = build_model(args)
    if metadata['epoch'] != DATA_EPOCH or round(100*metadata['expected_metrics'][0], 6) != 30.354534:
        raise ValueError('Expected original epoch86 EMA with AP30.354534')
    frontend = model.frontend
    if (getattr(frontend, 'rank_by_native_class', False) or frontend.selection_penalty != 0
            or any(getattr(frontend, name, None) is not None for name in
                   ('quality_rank_head', 'neighbor_rank_head', 'fine_evidence_head',
                    'tangent_structure_head', 'coarse_geometry_head', 'query_gate'))):
        raise ValueError('The teacher must have no other C intervention')
    model = model.to(device).float().eval().requires_grad_(False)
    frozen = snapshot_frozen_state(model)
    if len(frozen) != 1284:
        raise RuntimeError('Expected all1284 original state tensors, without a trained head')
    torch.manual_seed(0)
    head = build_head(frontend, device)
    heads = dict(control=head, confirmed=copy.deepcopy(head))
    if sum(p.numel() for p in head.parameters()) != HEAD_PARAMETERS:
        raise RuntimeError('Use the existing9281-parameter joint_mlp')
    if any(torch.count_nonzero(p) for p in head.projection[-1].parameters()):
        raise RuntimeError('The head readout must start at zero')
    criterion = cfg.criterion.to(device).eval()
    if ('vfl' not in criterion.losses or criterion.alpha != .75 or criterion.gamma != 2.
            or criterion.weight_dict.get('loss_vfl') != 1. or criterion.weight_dict.get('loss_ddf', 0.) != 0.):
        raise ValueError('Require original VFL alpha.75/gamma2/weight1, DDFoff')
    metadata.update(method=METHOD, arms=dict(control='original full-pool multiclass proxy VFL',
        confirmed='same proxy VFL plus0.1 ranking of fixed-teacher broad-confirmed pairs'),
        seed=0, data_epoch=DATA_EPOCH, attempted_steps=STEPS, signal_steps=SIGNAL_STEPS,
        signal_images=256, signal_min_unique_extra_targets=SIGNAL_MIN_EXTRA,
        preflight_steps=PREFLIGHT_STEPS, evaluation_steps=[100, 200],
        signal_deduplication='image_id/gt_index; candidate identity counts additionally use original pool id',
        signal_rule='at least5 unique extra-domain confirmed targets; otherwise no preflight or200-step run',
        head_parameters=HEAD_PARAMETERS, head_mode='joint_mlp', paired_initialization_exact=True,
        output_layer_initialization='zero', original_detector_frozen=True, original_batchnorm_frozen=True,
        teacher='one original head-free detector shared by both arms, never updated',
        teacher_labels='original C full-pool Hungarian and broader joint-swap own-slot confirmation; '
            'all original budgeted GT coverage atIoU.5/.75 protected per image',
        teacher_inputs='same immutable first-forward detached Cmax/fusion32/memory256 for both external heads',
        original_pool_class_logits_boxes_memory_and_boundary_evidence_unchanged=True,
        ranking='softplus(actual scalar score_negative - actual scalar score_positive); not GT-class logits',
        rank_weight=RANK_WEIGHT, rank_normalization='all-rank mean confirmed pair count clamped to one',
        vfl_normalization='all-rank mean GT count clamped to one',
        gradient_inspection='preflight only; pool and0.1ranking gradients at scalar scores, not parameter norms',
        training_forward_count=2, additional_full_teacher_forward_per_batch=1,
        forward_sharing='both arms use one baseline and one probe teacher forward per actual batch',
        additional_image_sampling_per_inference=False,
        training_sampling='one additional full teacher forward includes normal original image sampling',
        inference='only one9281 scalar head; no teacher probe, GT, confirmation or STE',
        optimizer='AdamW', lr=LR, weight_decay=0., clip_grad_norm=1., dtype='float32',
        train_batch_size=16, val_batch_size=32, image_size=[640, 640], num_queries=300,
        candidate_pool=1200, g5_layers=6, ddf_weight=0., original_q_and_detach_rules_preserved=True,
        initialization_component='ema.module', evaluation_component='model', new_ema=False,
        phases='signal0updates; fresh2step preflight discarded; fresh200steps, same seed/dataepoch',
        checkpoint_payload='external head and optimizer plus original source checkpoint reference',
        off_comparison='valid source control because all original parameters and buffers are frozen',
        interpretation='Teacher labels come from joint swaps; confirmation is not a single-candidate causal proof',
        further_confirmation_rule='approximately+0.15AP/+0.10APs versus source and consistent100/200 direction')
    check_teacher(model, heads)
    return cfg, model, heads, criterion, frozen, metadata


def snapshot_first(capture, output):
    return dict(pool=capture.pool, inputs=capture.inputs(), raw_evidence=capture.raw_evidence,
                native=capture_native(capture), output=output)


def probe_forward(model, capture, swap, images, first, override, inspect):
    if swap.selected_override is not None:
        raise RuntimeError('Previous teacher override was not cleared')
    swap.selected_override = override
    try:
        output, execution = detector_forward(model, images, inspect)
        for key in ('ids', 'boxes', 'base_logits', 'logits', 'memory', 'coarse_unact',
                    'selection_scores', 'selected_local'):
            if not torch.equal(swap.original_pool[key], first['pool'][key]):
                raise RuntimeError(f'Teacher probe changed original pool {key}')
        check_native_exact(first['native'], capture)
        if (not torch.equal(swap.raw_evidence, first['raw_evidence'])
                or not torch.equal(capture.pool['selected_local'], override)):
            raise RuntimeError('Teacher probe evidence or selected identities differ')
        return output, execution
    finally:
        swap.selected_override = None


def teacher_batch(model, capture, swap, criterion, images, targets, inspect):
    original, execution = detector_forward(model, images, inspect)
    first = snapshot_first(capture, original)
    pool = first['pool']
    if pool['logits'].shape[1:] != (1200, 10) or pool['selected_local'].shape[1:] != (300,):
        raise RuntimeError('Expected original pool1200/query300')
    if not torch.equal(first['inputs'][0], pool['logits'].amax(-1)):
        raise RuntimeError('Teacher base score must be the original C maximum')
    actual = dict(pred_logits=pool['logits'], pred_boxes=pool['boxes'])
    with torch.no_grad():
        indices = criterion.matcher(actual, targets)['indices']
        override, swaps = plan_broader_swaps(pool, original, targets, indices, [False]*len(targets))
        probe, probe_execution = probe_forward(model, capture, swap, images, first, override, inspect)
        pairs, stats = build_broad_confirmed_pairs(original, probe, targets, swaps)
        loss_meta = criterion.get_loss_meta_info('vfl', actual, targets, indices)
    first.update(actual=actual, indices=indices, loss_meta=loss_meta,
                 execution=execution, probe_execution=probe_execution)
    return first, pairs, stats


def shadow_from_first(scorer, first):
    if any(value.requires_grad for value in first['inputs']):
        raise RuntimeError('Teacher inputs must be detached')
    scores = scorer(*first['inputs'])
    proxy = independent_proxy_logits(first['pool']['logits'], scores)
    error = float((proxy.detach().amax(-1)-scores.detach()).abs().max())
    if error > 1e-6:
        raise RuntimeError('Proxy maximum must equal the live scalar selection score')
    # The teacher remains headOFF, so its scores intentionally differ after updates.
    return scores, proxy, error


def confirmed_identities(pairs, targets, pool):
    result = {key: set() for key in ('all_targets', 'extra_targets', 'all_candidates', 'extra_candidates')}
    for batch, positive, gt, qualified in zip(*(pairs[key].detach().cpu().tolist() for key in
            ('batch_indices', 'pos_pool_indices', 'gt_indices', 'qualified'))):
        image_id = int(targets[batch]['image_id'])
        target_id = (image_id, gt)
        candidate_id = (image_id, int(pool['ids'][batch, positive]), gt)
        result['all_targets'].add(target_id)
        result['all_candidates'].add(candidate_id)
        if not qualified:
            result['extra_targets'].add(target_id)
            result['extra_candidates'].add(candidate_id)
    return result


def global_counts(stats, device):
    keys = list(stats)
    values = torch.tensor([stats[key] for key in keys], device=device, dtype=torch.int64)
    torch.distributed.all_reduce(values)
    return dict(zip(keys, (int(value) for value in values)))


def actual_head_check(model, head, capture, images, first, step):
    with torch.no_grad(), attached_head(model, head):
        output, _ = detector_forward(model, images, inspect=True)
        scores = head(*first['inputs'])
    check_native_exact(first['native'], capture)
    error = float((scores-capture.pool['selection_scores']).abs().max())
    expected = scores.argsort(dim=1, descending=True, stable=True)[:, :300]
    if error > 1e-6 or not torch.equal(expected, capture.pool['selected_local']):
        raise RuntimeError('Installed native head selection differs from shadow scoring')
    if step == 0 and any(not torch.equal(output[key], first['output'][key])
                         for key in ('pred_logits', 'pred_boxes')):
        raise RuntimeError('Zero head must exactly preserve teacher predictions')
    return error


def inspect_score_gradients(vfl, ranking, scores, pairs):
    pool_grad, = torch.autograd.grad(vfl, scores, retain_graph=True)
    rank_grad, = torch.autograd.grad(RANK_WEIGHT*ranking, scores, retain_graph=True)
    if not bool(torch.isfinite(pool_grad).all() and torch.isfinite(rank_grad).all()):
        raise RuntimeError('Nonfinite preflight scalar-score gradients')
    extra = ~pairs['qualified']
    b, p = pairs['batch_indices'][extra], pairs['pos_pool_indices'][extra]
    vg, rg = pool_grad[b, p], rank_grad[b, p]
    values = scores.new_tensor([float(pool_grad.square().sum()), float(rank_grad.square().sum()),
        float((pool_grad*rank_grad).sum()), vg.numel(), int((vg < 0).sum()), int((vg > 0).sum()),
        int((vg == 0).sum()), int((rg < 0).sum()), int((rg > 0).sum()), int((rg == 0).sum()),
        float(vg.abs().sum()), float(rg.abs().sum()), float(vg.sum()), float(rg.sum())], dtype=torch.float64)
    torch.distributed.all_reduce(values)
    x = values.tolist()
    if pairs['batch_indices'].numel() and not float(rank_grad.norm()) > 0:
        raise RuntimeError('A nonempty confirmed set must have a ranking score gradient')
    n = int(x[3])
    return dict(pool_global_score_gradient_norm=math.sqrt(x[0]),
        weighted_rank_global_score_gradient_norm=math.sqrt(x[1]),
        score_gradient_cosine=x[2]/math.sqrt(x[0]*x[1]) if x[0]*x[1] > 0 else None,
        extra_confirmed_count=n, extra_pool_increase=int(x[4]), extra_pool_decrease=int(x[5]),
        extra_pool_zero=int(x[6]), extra_rank_increase=int(x[7]), extra_rank_decrease=int(x[8]),
        extra_rank_zero=int(x[9]), extra_pool_abs_mean=x[10]/n if n else None,
        extra_weighted_rank_abs_mean=x[11]/n if n else None,
        extra_pool_signed_mean=x[12]/n if n else None,
        extra_weighted_rank_signed_mean=x[13]/n if n else None,
        gradient_layer='actual scalar scores; negative derivative means score increase')


def train_batch(model, heads, capture, parallel, optimizers, criterion, images, targets,
                first, pairs, stats, step, inspect):
    count = images.new_tensor(sum(len(target['labels']) for target in targets))
    torch.distributed.all_reduce(count)
    gt_normalizer = float((count/dist_utils.get_world_size()).clamp(min=1))
    pair_normalizer = max(stats['confirmed_pairs']/dist_utils.get_world_size(), 1.)
    rng, rows, first_after = capture_torch_rng(), {}, None
    for arm in ARMS:
        if arm == ARMS[1]:
            restore_torch_rng(rng)
        optimizers[arm].zero_grad(set_to_none=True)
        actual_error = actual_head_check(model, heads[arm], capture, images, first, step) if inspect else None
        scores, proxy, error = shadow_from_first(parallel[arm], first)
        vfl = criterion.loss_labels_vfl(dict(first['actual'], pred_logits=proxy), targets,
            first['indices'], gt_normalizer, **first['loss_meta'])['loss_vfl'] * criterion.weight_dict['loss_vfl']
        ranking = confirmed_ranking_loss(scores, pairs, pair_normalizer)
        loss = vfl + (RANK_WEIGHT if arm == 'confirmed' else 0.)*ranking
        if any(not bool(torch.isfinite(value)) for value in (vfl, ranking, loss)):
            raise RuntimeError('Nonfinite proxy VFL or confirmed ranking loss')
        inspection = inspect_score_gradients(vfl, ranking, scores, pairs) if inspect else None
        loss.backward()
        gradients, gradient_report = head_gradient_report(heads[arm], step)
        sync_error = None
        if inspect:
            average = gradients.clone()
            torch.distributed.all_reduce(average)
            average.div_(dist_utils.get_world_size())
            sync_error = float((gradients-average).abs().max())
            if not torch.allclose(gradients, average, rtol=1e-5, atol=1e-7):
                raise RuntimeError('External head gradients differ across ranks')
        norm = float(torch.nn.utils.clip_grad_norm_(heads[arm].parameters(), 1.))
        if not math.isfinite(norm):
            raise RuntimeError('Nonfinite FP32 gradient norm')
        losses = images.new_tensor([float(vfl.detach()), float(ranking.detach()), float(loss.detach())])
        torch.distributed.all_reduce(losses)
        losses /= dist_utils.get_world_size()
        residual = scores.detach()-first['inputs'][0]
        rows[arm] = dict(loss=float(loss.detach()), global_mean_vfl=float(losses[0]),
            global_mean_rank=float(losses[1]), global_mean_loss=float(losses[2]),
            applied_rank_weight=RANK_WEIGHT if arm == 'confirmed' else 0.,
            gt_normalizer=gt_normalizer, pair_normalizer=pair_normalizer,
            local_confirmed_pairs=pairs['batch_indices'].numel(), score_gradient=inspection,
            proxy_max_vs_live_score_error=error, preflight_actual_shadow_error=actual_error,
            gradient_sync_max_abs=sync_error, preclip_norm=norm,
            residual_abs_mean=float(residual.abs().mean()), residual_abs_max=float(residual.abs().max()),
            first_teacher_inputs_used=True, **gradient_report)
        after = capture_torch_rng()
        if first_after is None:
            first_after = after
        elif not same_torch_rng(first_after, after):
            raise RuntimeError('Paired head paths consumed different Torch RNG trajectories')
    check_teacher(model, heads)
    for optimizer in optimizers.values():
        optimizer.step()
    return rows


def evaluate_arm(cfg, model, head, criterion, loader, device, arm, enabled=True):
    with attached_head(model, head, enabled):
        result = evaluate_model(cfg, model, criterion, loader, device, DATA_EPOCH)
    result.update(arm=arm, independent_selection_head_enabled=enabled, head_parameters=HEAD_PARAMETERS,
                  original_detector_frozen=True, teacher_probe_at_inference=False)
    return result


def save_evaluation(cfg, model, heads, criterion, optimizers, loader, device, output, step, metadata):
    cases = {arm: evaluate_arm(cfg, model, heads[arm], criterion, loader, device, arm) for arm in ARMS}
    result = dict(step=step, cases=cases, confirmed_minus_control_points=[100*(a-b) for a,b in
        zip(cases['confirmed']['metrics12'], cases['control']['metrics12'])],
        delta_initial_points={arm:[100*(a-b) for a,b in zip(cases[arm]['metrics12'], metadata['expected_metrics'])]
                              for arm in ARMS})
    if dist_utils.is_main_process():
        write_json(output/f'comparison_step_{step:03d}.json', result)
        for arm in ARMS:
            torch.save(dict(head={k:v.detach().cpu() for k,v in heads[arm].state_dict().items()},
                head_mode='joint_mlp', optimizer=optimizers[arm].state_dict(), arm=arm, step=step,
                method=METHOD, source_checkpoint=metadata['checkpoint'], source_component='ema.module',
                initialization=metadata, metrics=cases[arm], original_detector_frozen=True),
                output/f'{arm}_step_{step:03d}.pth')
        print(json.dumps(dict(step=step, confirmed_minus_control_points=result['confirmed_minus_control_points'],
                              delta_initial_points=result['delta_initial_points'])), flush=True)
    torch.distributed.barrier()
    return result


def validate_phase(args, output):
    if args.phase == 'signal':
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
        torch.distributed.barrier()
        return
    signal = json.loads((output/'signal.json').read_text())
    meta = signal['initialization']
    if (not signal['passed'] or signal['unique_confirmed']['extra_targets'] < SIGNAL_MIN_EXTRA
            or meta['method'] != METHOD or meta['checkpoint'] != str(args.checkpoint.resolve())
            or meta['config'] != str(args.config.resolve()) or signal['training_updates'] != 0
            or meta['signal_steps'] != SIGNAL_STEPS):
        raise ValueError('This experiment requires its own passed256-image zero-update signal check')
    if args.phase == 'train':
        report = json.loads((output/'preflight.json').read_text())
        if (not report['passed'] or report['initialization'] != meta or len(report['ranks']) != 8
                or report['successful_updates'] != PREFLIGHT_STEPS
                or (output/'training_started.json').exists()):
            raise ValueError('Fresh training requires this experiment\'s passed two-step preflight')


def run(args):
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected exactly one complete eight-GPU node')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    output = args.output.resolve()
    validate_phase(args, output)
    cfg, model, heads, criterion, frozen, metadata = build_pair(args, device)
    val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    val_loader.generator = torch.Generator().manual_seed(100000+rank)
    if args.phase == 'signal' and rank == 0:
        write_json(output/'settings.json', metadata)
        write_json(output/'source.json', dict(source=str(ROOT), entry=str(Path(__file__).resolve()),
            helper=str(ROOT/'tools/c_broad_confirmed.py'), planner=str(ROOT/'tools/c_broader_swap_oracle.py'),
            config=metadata['config'], checkpoint=metadata['checkpoint'], reference=str(args.reference.resolve())))
    if args.phase == 'preflight':
        initial = {arm:evaluate_arm(cfg, model, heads[arm], criterion, val_loader, device, arm) for arm in ARMS}
        if any(case['metrics12'] != metadata['expected_metrics'] for case in initial.values()):
            raise RuntimeError('Initial zero heads must reproduce all twelve source metrics exactly')
        if rank == 0:
            write_json(output/'initial_evaluation.json', dict(cases=initial, source_metrics_exact=True))
    parallel, optimizers = {}, {}
    if args.phase != 'signal':
        parallel = {arm:torch.nn.parallel.DistributedDataParallel(heads[arm], device_ids=[device.index],
                    broadcast_buffers=False) for arm in ARMS}
        optimizers = {arm:torch.optim.AdamW(heads[arm].parameters(), lr=LR, weight_decay=0., betas=(.9,.999))
                      for arm in ARMS}
    loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
    loader.generator = torch.Generator().manual_seed(rank)
    loader.sampler.seed = 0
    loader.set_epoch(DATA_EPOCH)
    loader.sampler.set_epoch(DATA_EPOCH)
    if len(loader) != 404 or loader.batch_size != 2:
        raise ValueError('Expected404 batches and global batch16')
    dist_utils.setup_seed(rank)
    iterator = iter(loader)
    attempts = dict(signal=SIGNAL_STEPS, preflight=PREFLIGHT_STEPS, train=STEPS)[args.phase]
    unique = {key:set() for key in ('all_targets','extra_targets','all_candidates','extra_candidates')}
    traces, checks, totals, evaluations = [], [], {}, {}
    start = time.monotonic()
    if args.phase == 'train' and rank == 0:
        write_json(output/'training_started.json', metadata)
    for step in range(attempts):
        images, targets = next(iterator)
        if tuple(images.shape[-2:]) != (640,640):
            raise RuntimeError('Expected existing fixed640 late-stage augmentation')
        traces.append([int(target['image_id']) for target in targets])
        images = images.to(device)
        targets = [{key:value.to(device) if isinstance(value,torch.Tensor) else value
                    for key,value in target.items()} for target in targets]
        with IndependentMissedCapture(model) as capture, QualifiedSwapContext(model) as swap:
            first, pairs, stats = teacher_batch(model, capture, swap, criterion, images, targets,
                                               inspect=args.phase != 'train')
            for key, values in confirmed_identities(pairs, targets, first['pool']).items():
                unique[key].update(values)
            stats = global_counts(stats, device)
            for key,value in stats.items():
                totals[key] = totals.get(key,0)+value
            arms = {} if args.phase == 'signal' else train_batch(model, heads, capture, parallel,
                optimizers, criterion, images, targets, first, pairs, stats, step,
                inspect=args.phase == 'preflight')
            row = dict(step=step+1, successful_updates=0 if args.phase=='signal' else step+1,
                skipped_updates=0, teacher=stats, arms=arms, paired_torch_rng_exact=True,
                shared_teacher_labels_and_inputs=True, original_pool_and_evidence_exact=True,
                original_execution=first['execution'], probe_execution=first['probe_execution'],
                elapsed_seconds=time.monotonic()-start)
        if args.phase != 'train':
            checks.append(row)
        if rank == 0:
            with (output/f'{args.phase}_metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False)+'\n')
            if step == 0 or (step+1)%20 == 0:
                print(json.dumps(dict(phase=args.phase, step=step+1, confirmed_pairs=stats['confirmed_pairs'],
                    confirmed_extra=stats['confirmed_extra'], elapsed_seconds=row['elapsed_seconds'])), flush=True)
        del first, pairs, images, targets
        if args.phase == 'train' and step+1 in (100,200):
            evaluations[str(step+1)] = save_evaluation(cfg, model, heads, criterion, optimizers,
                val_loader, device, output, step+1, metadata)
    check_teacher(model, heads)
    check_frozen_state(model, frozen)
    gathered = dist_utils.all_gather(dict(rank=rank, successful_updates=0 if args.phase=='signal' else attempts,
        skipped_updates=0, original_parameters_and_all_buffers_exact=True, input_trace=traces,
        unique_confirmed={key:sorted(value) for key,value in unique.items()}, records=checks))
    merged = {key:set() for key in unique}
    for shard in gathered:
        for key,values in shard['unique_confirmed'].items():
            merged[key].update(tuple(value) for value in values)
    unique_counts = {key:len(value) for key,value in merged.items()}
    disabled = {}
    if args.phase == 'train':
        for arm in ARMS:
            disabled[arm] = evaluate_arm(cfg, model, heads[arm], criterion, val_loader, device, arm, enabled=False)
            if disabled[arm]['metrics12'] != metadata['expected_metrics']:
                raise RuntimeError('HeadOFF must exactly restore all twelve source metrics')
        check_frozen_state(model, frozen)
    if rank == 0:
        passed = args.phase != 'signal' or unique_counts['extra_targets'] >= SIGNAL_MIN_EXTRA
        report = dict(passed=passed, checks_passed=True, phase=args.phase, initialization=metadata,
            status='passed' if passed else 'insufficient_unique_extra_confirmed_signal', ranks=gathered,
            successful_updates=0 if args.phase=='signal' else attempts, skipped_updates=0,
            training_updates=0 if args.phase=='signal' else attempts, teacher_totals=totals,
            unique_confirmed=unique_counts, frozen_state_exact=True, teacher_head_absent=True,
            preflight_updates_discarded=args.phase=='preflight', elapsed_seconds=time.monotonic()-start)
        write_json(output/f'{args.phase}.json',report)
        if not passed:
            write_json(output/'training_skipped.json', dict(method=METHOD, training_updates=0,
                reason='fixed256-image signal did not reach5 unique extra-domain confirmed targets',
                unique_confirmed=unique_counts, no_data_seed_threshold_changes=True))
        if args.phase == 'train':
            write_json(output/'off_evaluation.json',dict(cases=disabled,source_metrics_exact=True))
            write_json(output/'final_comparison.json',dict(report,evaluations=evaluations,off=disabled,off_metrics_exact=True))
        print(json.dumps(dict(phase=args.phase,passed=passed,unique_confirmed=unique_counts)),flush=True)
    dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','reference','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--phase',choices=('signal','preflight','train'),required=True)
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
