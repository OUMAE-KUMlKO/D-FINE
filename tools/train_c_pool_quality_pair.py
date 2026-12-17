#!/usr/bin/env python3
"""Frozen-detector pair: multiclass proxy VFL versus class-agnostic full-pool quality VFL."""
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
)
from tools.c_pool_quality_supervision import pool_quality_targets, pool_quality_vfl
from tools.train_c_independent_missed_ranking_pair import (
    capture_native, check_native_exact, head_gradient_report,
)
from tools.train_c_qualified_missed_ranking_pair import detector_forward
from tools.train_c_quality_rank_head import (
    build_model, evaluate_model, snapshot_frozen_state, check_frozen_state, write_json,
)
from tools.train_g5_cache_adaptation_pair import capture_torch_rng, restore_torch_rng, same_torch_rng

METHOD = 'frozen_independent_selection_head_full_pool_class_vfl_vs_quality_vfl'
ARMS = ('class_vfl', 'quality_vfl')
STEPS, DATA_EPOCH, HEAD_PARAMETERS = 200, 85, 9281
LR = 1e-3


def check_trainable(models, heads):
    for arm in ARMS:
        current = models[arm]
        active = {id(parameter) for parameter in current.parameters() if parameter.requires_grad}
        if (active != {id(parameter) for parameter in heads[arm].parameters()}
                or current.frontend.quality_rank_head is not heads[arm]):
            raise RuntimeError('Only the newly registered independent selection head may be trainable')
        if any(module.training for module in current.modules()
               if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)):
            raise RuntimeError('Original BatchNorm statistics must remain frozen')
        if any(parameter.grad is not None for parameter in current.parameters() if not parameter.requires_grad):
            raise RuntimeError('An original frozen parameter received a gradient')
    if ({id(parameter) for parameter in heads[ARMS[0]].parameters()}
            & {id(parameter) for parameter in heads[ARMS[1]].parameters()}):
        raise RuntimeError('The two new heads must not share parameters')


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
    models = {ARMS[0]: model, ARMS[1]: copy.deepcopy(model)}
    if any(not torch.equal(value, models[ARMS[1]].state_dict()[name])
           for name, value in model.state_dict().items()):
        raise RuntimeError('Paired original detector states differ')
    frozen = {arm: snapshot_frozen_state(current) for arm, current in models.items()}
    heads, captures = {}, {}
    torch.manual_seed(0)
    for arm in ARMS:
        current = models[arm].to(device).eval()
        heads[arm] = install_independent_missed_head(current).float().eval()
        if heads[arm].mode != 'joint_mlp' or sum(p.numel() for p in heads[arm].parameters()) != HEAD_PARAMETERS:
            raise RuntimeError('Use the existing 9,281-parameter joint_mlp head')
        captures[arm] = IndependentMissedCapture(current)
    heads[ARMS[1]].load_state_dict(heads[ARMS[0]].state_dict(), strict=True)
    if any(not torch.equal(value, heads[ARMS[1]].state_dict()[name])
           for name, value in heads[ARMS[0]].state_dict().items()):
        raise RuntimeError('Paired independent head initializations differ')
    if any(torch.count_nonzero(parameter) for parameter in heads[ARMS[0]].projection[-1].parameters()):
        raise RuntimeError('Head output layer must start at exact zero')
    criterion = cfg.criterion.to(device).eval()
    if ('vfl' not in criterion.losses or criterion.alpha != .75 or criterion.gamma != 2.
            or criterion.weight_dict.get('loss_vfl') != 1. or criterion.weight_dict.get('loss_ddf', 0.) != 0.):
        raise ValueError('Original VFL alpha.75/gamma2/weight1 and disabled DDF are required')
    metadata.update(method=METHOD, seed=0, data_epoch=DATA_EPOCH, attempted_steps=STEPS,
        arms=dict(class_vfl='original multiclass VFL on C logits plus per-candidate scalar residual',
                  quality_vfl='class-agnostic scalar VFL on actual selection score, full-pool matched coarse IoU'),
        head_parameters=HEAD_PARAMETERS, new_parameters=HEAD_PARAMETERS, head_mode='joint_mlp',
        inputs='detached original C fusion32 and normalized encoder memory256',
        paired_head_initialization_exact=True, output_layer_initialization='zero',
        original_detector_frozen=True, original_batchnorm_frozen=True, original_c_scoring_frozen=True,
        additional_image_sampling=False, intervention='same scalar residual selection head in both arms',
        original_pool_class_logits_boxes_memory_and_boundary_evidence_unchanged=True,
        proxy_logits='original detached C logits plus identical per-candidate scalar selection-score residual',
        proxy_is_training_only=True, actual_max_proxy_equals_selection_scores=True,
        matching='original full1200 C logits and coarse boxes Hungarian, never proxy logits or final outputs',
        quality_target='coarse IoU of every Hungarian-matched pool candidate; q=0 matches remain positive',
        quality_negative='every unmatched pool candidate; no class dimension',
        selected_only_supervision=False, final_decoder_supervision=False,
        gt_class_eligibility_filter=False, gt_normalization='all-rank mean GT count clamped to one',
        vfl_alpha=.75, vfl_gamma=2., vfl_weight=1., focal_weight_detached=True,
        optimizer='AdamW', lr=LR, weight_decay=0., clip_grad_norm=1., dtype='float32',
        train_batch_size=16, val_batch_size=32, image_size=[640, 640],
        num_queries=300, candidate_pool=1200, g5_layers=6, ddf_weight=0.,
        initialization_component='ema.module', evaluation_component='model', new_ema=False,
        original_q_g5_modules_and_detach_rules_preserved=True, preflight_updates_discarded=True,
        preflight_steps=2, evaluation_steps=[100, 200],
        off_comparison='valid source control because all original parameters and buffers remain frozen',
        checkpoint_payload='independent head/optimizer plus original checkpoint reference',
        interpretation='Tests whether scalar quality supervision reduces pressure on already useful queries; '
            'not evidence of improved high-quality missed candidates. Class dimension, negative terms and '
            'gradient scale differ between objectives; this is not a gradient-direction-only intervention.',
        further_confirmation_rule='consistent positive AP/APs at100/200 versus original and class_vfl; '
            'approximately+0.15AP/+0.10APs versus original before further confirmation')
    check_trainable(models, heads)
    return cfg, models, heads, captures, criterion, frozen, metadata


def pool_supervision(arm, criterion, pool, targets, indices, live_scores, normalizer):
    """Use all original pool matches for both objectives; only the head receives gradients."""
    proxy = independent_proxy_logits(pool['logits'], live_scores)
    quality, positive = pool_quality_targets(pool, targets, indices)
    if arm == 'class_vfl':
        actual = dict(pred_logits=pool['logits'], pred_boxes=pool['boxes'])
        with torch.no_grad():
            loss_meta = criterion.get_loss_meta_info('vfl', actual, targets, indices)
        loss = criterion.loss_labels_vfl(dict(actual, pred_logits=proxy), targets, indices,
                                         normalizer, **loss_meta)['loss_vfl']
    elif arm == 'quality_vfl':
        loss = pool_quality_vfl(live_scores, quality, positive, normalizer,
                                alpha=criterion.alpha, gamma=criterion.gamma)
    else:
        raise ValueError(f'Unknown supervision arm: {arm}')
    return loss * criterion.weight_dict['loss_vfl'], proxy, quality, positive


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
            raise RuntimeError('Zero head must exactly reproduce original selection and predictions')
        if first is not None and any(not torch.equal(first[key], enabled[key]) for key in ('pred_logits', 'pred_boxes')):
            raise RuntimeError('Initial paired predictions differ')
        first = enabled
        reports[arm] = dict(on_off_predictions_exact=True, original_pool_and_evidence_exact=True, execution=execution)
    return dict(pair_predictions_exact=True, arms=reports)


def train_batch(models, heads, captures, parallel, criterion, optimizers, images, targets, step, inspect):
    normalizer = images.new_tensor(sum(len(target['labels']) for target in targets))
    torch.distributed.all_reduce(normalizer)
    normalizer = float((normalizer/dist_utils.get_world_size()).clamp(min=1))
    rng = capture_torch_rng()
    rows, first_native, first_targets = {}, None, None
    for arm in ARMS:
        if arm == ARMS[1]:
            restore_torch_rng(rng)
        optimizers[arm].zero_grad(set_to_none=True)
        _output, execution = detector_forward(models[arm], images, inspect)
        capture, pool = captures[arm], captures[arm].pool
        if pool['logits'].shape[1:] != (1200, 10) or pool['selected_local'].shape[1:] != (300,):
            raise RuntimeError('Expected full VisDrone C pool1200 and query300')
        if first_native is None:
            first_native = capture_native(capture)
        else:
            check_native_exact(first_native, capture)
        with torch.no_grad():
            indices = criterion.matcher(dict(pred_logits=pool['logits'], pred_boxes=pool['boxes']), targets)['indices']
        inputs = capture.inputs()
        if any(value.requires_grad for value in inputs):
            raise RuntimeError('Head inputs must remain detached')
        live_scores = parallel[arm](*inputs)
        loss, proxy, quality, positive = pool_supervision(
            arm, criterion, pool, targets, indices, live_scores, normalizer)
        if capture.pool is not pool:
            raise RuntimeError('Shadow head overwrote actual pool capture')
        if first_targets is None:
            first_targets = quality, positive
        elif not torch.equal(quality, first_targets[0]) or not torch.equal(positive, first_targets[1]):
            raise RuntimeError('Original full-pool matched quality targets differ between arms')
        score_error = float((live_scores.detach()-pool['selection_scores']).abs().max())
        proxy_error = float((proxy.detach().amax(-1)-pool['selection_scores']).abs().max())
        if score_error > 1e-6 or proxy_error > 1e-6:
            raise RuntimeError('Shadow scores or proxy maxima disagree with actual selection scores')
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('Nonfinite VFL loss')
        inspection = None
        if inspect:
            gradient = torch.autograd.grad(loss, live_scores, retain_graph=True)[0].detach()
            if not bool(torch.isfinite(gradient).all()):
                raise RuntimeError('Nonfinite selection-score gradient')
            squared_norm = gradient.square().sum()
            torch.distributed.all_reduce(squared_norm)
            if not float(squared_norm) > 0:
                raise RuntimeError('Selection-score supervision has no global gradient')
            inspection = dict(local_norm=float(gradient.norm()), global_norm=float(squared_norm.sqrt()),
                              stops_at_selection_scores=True)
        loss.backward()
        gradients, gradient_report = head_gradient_report(heads[arm], step)
        sync_error = None
        if inspect:
            average = gradients.clone()
            torch.distributed.all_reduce(average)
            average.div_(dist_utils.get_world_size())
            sync_error = float((gradients-average).abs().max())
            if not torch.allclose(gradients, average, rtol=1e-5, atol=1e-7):
                raise RuntimeError('Head parameter gradients differ across ranks')
            check_trainable(models, heads)
        norm = float(torch.nn.utils.clip_grad_norm_(heads[arm].parameters(), 1.))
        if not math.isfinite(norm):
            raise RuntimeError('Nonfinite FP32 gradient norm')
        statistics = images.new_tensor([float(loss.detach()), positive.numel(), int(positive.sum()),
                                       int((positive & (quality == 0)).sum())])
        torch.distributed.all_reduce(statistics)
        residual = live_scores.detach()-pool['logits'].amax(-1)
        rows[arm] = dict(loss=float(loss.detach()), global_mean_loss=float(statistics[0]/8),
            gt_normalizer=normalizer, local_pool_candidates=positive.numel(),
            global_pool_candidates=int(statistics[1]), local_matched_candidates=int(positive.sum()),
            global_matched_candidates=int(statistics[2]), global_zero_iou_matches=int(statistics[3]),
            global_unmatched_candidates=int(statistics[1]-statistics[2]),
            supervised_dimensions=10 if arm == 'class_vfl' else 1,
            selection_score_gradient=inspection, preclip_norm=norm, gradient_sync_max_abs=sync_error,
            actual_shadow_score_max_abs_error=score_error, proxy_max_vs_actual_score_max_abs_error=proxy_error,
            residual_abs_mean=float(residual.abs().mean()), residual_abs_max=float(residual.abs().max()),
            original_pool_classes_boxes_memory_and_evidence_exact=True,
            original_pool_quality_targets_exact=True, execution=execution, **gradient_report)
        after = capture_torch_rng()
        if arm == ARMS[0]:
            first_after = after
        elif not same_torch_rng(first_after, after):
            raise RuntimeError('Paired execution consumed different Torch RNG trajectories')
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
        quality_vfl_minus_class_vfl_points=[100*(a-b) for a, b in
            zip(results[ARMS[1]]['metrics12'], results[ARMS[0]]['metrics12'])],
        delta_initial_points={arm: [100*(a-b) for a, b in
            zip(results[arm]['metrics12'], metadata['expected_metrics'])] for arm in ARMS})
    if dist_utils.is_main_process():
        write_json(output/f'comparison_step_{step:03d}.json', comparison)
        for arm in ARMS:
            torch.save(dict(head={key: value.detach().cpu() for key, value in heads[arm].state_dict().items()},
                head_mode='joint_mlp', optimizer=optimizers[arm].state_dict(), arm=arm, step=step, method=METHOD,
                source_checkpoint=metadata['checkpoint'], source_component='ema.module',
                initialization=metadata, metrics=results[arm], original_detector_frozen=True),
                output/f'{arm}_step_{step:03d}.pth')
        print(json.dumps(dict(step=step,
            quality_vfl_minus_class_vfl_points=comparison['quality_vfl_minus_class_vfl_points'],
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
                    or set(metadata['arms']) != set(ARMS)
                    or metadata['head_parameters'] != HEAD_PARAMETERS or metadata['lr'] != LR
                    or metadata['attempted_steps'] != STEPS or metadata['preflight_steps'] != 2
                    or report['successful_updates'] != 2 or (output/'training_started.json').exists()):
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
            initial = {arm: evaluate_arm(cfg, models[arm], heads[arm], criterion, val_loader, device, arm)
                       for arm in ARMS}
            if any(case['metrics12'] != metadata['expected_metrics'] for case in initial.values()):
                raise RuntimeError('Initial paired heads must exactly reproduce all twelve source metrics')
            if rank == 0:
                write_json(output/'initial_evaluation.json', dict(cases=initial, source_metrics_exact=True, **initial_check))
                write_json(output/'settings.json', metadata)
                write_json(output/'source.json', dict(source=str(ROOT), entry=str(Path(__file__).resolve()),
                    target_module=str(ROOT/'tools/c_pool_quality_supervision.py'),
                    head_capture_module=str(ROOT/'tools/c_independent_missed_ranking.py'),
                    config=metadata['config'], checkpoint=metadata['checkpoint'], reference=str(args.reference.resolve())))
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
                        global_matched_candidates=rows[ARMS[0]]['global_matched_candidates'],
                        elapsed_seconds=row['elapsed_seconds'])), flush=True)
            del images, targets
            if args.phase == 'train' and step+1 in (100, 200):
                evaluations[str(step+1)] = save_evaluation(cfg, models, heads, criterion,
                    optimizers, val_loader, device, output, step+1, metadata)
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
                    raise RuntimeError(f'{arm}: head OFF must exactly restore all source metrics')
                check_frozen_state(models[arm], frozen[arm])
                heads[arm].enabled = True
            if rank == 0:
                write_json(output/'off_evaluation.json', dict(cases=disabled, source_metrics_exact=True))
        if rank == 0:
            summary = dict(passed=True, phase=args.phase, initialization=metadata, ranks=gathered,
                successful_updates=attempts, skipped_updates=0, frozen_state_exact=True,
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
