#!/usr/bin/env python3
"""Frozen-detector pair: anchor-center versus coarse-box-center point information."""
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
from tools.c_independent_missed_ranking import independent_proxy_logits
from tools.c_center_information import install_center_information_head, CenterInformationContext
from tools.train_c_independent_missed_ranking_pair import (
    capture_native, check_native_exact, head_gradient_report,
)
from tools.train_c_qualified_missed_ranking_pair import detector_forward
from tools.train_c_quality_rank_head import (
    build_model, evaluate_model, snapshot_frozen_state, check_frozen_state, write_json,
)
from tools.train_g5_cache_adaptation_pair import capture_torch_rng, restore_torch_rng, same_torch_rng

METHOD = 'frozen_c_equal_point_heads_anchor_vs_coarse_box_center'
ARMS = ('anchor', 'center')
STEPS, DATA_EPOCH, HEAD_PARAMETERS = 200, 85, 10305
LR = 1e-3


def check_trainable(models, heads):
    for arm in ARMS:
        current = models[arm]
        active = {id(parameter) for parameter in current.parameters() if parameter.requires_grad}
        if (active != {id(parameter) for parameter in heads[arm].parameters()}
                or current.frontend.center_rank_head is not heads[arm]):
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
                   ('quality_rank_head', 'neighbor_rank_head', 'center_rank_head', 'fine_evidence_head', 'tangent_structure_head',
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
        heads[arm] = install_center_information_head(current).float().eval()
        if heads[arm].mode != 'center_information' or sum(p.numel() for p in heads[arm].parameters()) != HEAD_PARAMETERS:
            raise RuntimeError('Expected equal10,305-parameter point-information heads')
        captures[arm] = CenterInformationContext(current, mode=arm)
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
        arms=dict(anchor='one point at original encoder anchor center',
                  center='one point at predicted coarse-box center'),
        head_parameters=HEAD_PARAMETERS, new_parameters=HEAD_PARAMETERS, head_mode='center_information',
        head_structure='original fused32 plus LN(memory256) plus LN(point32); Linear320to32/GELU/Linear32to1; both LN have no affine parameters',
        inputs='detached Cmax, original fused32/memory256 and sampled point32',
        paired_head_initialization_exact=True, output_layer_initialization='zero',
        original_detector_frozen=True, original_batchnorm_frozen=True, original_c_scoring_frozen=True,
        additional_image_sampling=True, additional_points_per_candidate=1, additional_projection_or_convolution=False, intervention='scalar residual selection scores only; full selected tuple regather before Q',
        point_feature_source='existing original C projected32 stride8 feature map',
        point_coordinates='original encoder anchor center versus predicted coarse-box center, no learned offsets',
        original_pool_class_logits_boxes_memory_and_boundary_evidence_unchanged=True,
        proxy_logits='original detached C logits plus same per-candidate scalar residual',
        proxy_is_training_only=True, actual_max_proxy_equals_selection_scores=True,
        supervision='both arms identical fullpool1200 original Hungarian proxy VFL only',
        matching='original C logits and coarse boxes; no proxy/final matching',
        qualified_ranking_loss=False, targeted_cost_loss=False, straight_through_estimator=False,
        final_decoder_supervision=False, probe_forward=False, training_forward_count=1,
        gt_normalization='all-rank mean GT count clamped1', vfl_alpha=.75, vfl_gamma=2., vfl_weight=1.,
        optimizer='AdamW', lr=LR, weight_decay=0., clip_grad_norm=1., dtype='float32',
        train_batch_size=16, val_batch_size=32, image_size=[640, 640],
        num_queries=300, candidate_pool=1200, g5_layers=6, ddf_weight=0.,
        initialization_component='ema.module', evaluation_component='model', new_ema=False,
        original_q_g5_modules_and_detach_rules_preserved=True, preflight_updates_discarded=True,
        preflight_steps=2, evaluation_steps=[100, 200],
        evaluation_context='CenterInformationContext remains installed during ON and OFF evaluation; OFF uses head.enabled=False',
        off_comparison='source12 exact because all original state remains frozen',
        checkpoint_payload='point-information head/optimizer plus original checkpoint reference',
        interpretation='Equal structure and original detection supervision; compare the position of one additional point. No efficacy claim from training-loss differences or prior CPU subgroup associations alone.',
        further_confirmation_rule='consistent positive AP/APs at100/200 versus source and anchor; approximately+0.15AP/+0.10APs versus source before further confirmation')
    check_trainable(models, heads)
    return cfg, models, heads, captures, criterion, frozen, metadata


def pool_supervision(criterion, pool, targets, indices, live_scores, normalizer):
    proxy = independent_proxy_logits(pool['logits'], live_scores)
    actual = dict(pred_logits=pool['logits'], pred_boxes=pool['boxes'])
    with torch.no_grad():
        loss_meta = criterion.get_loss_meta_info('vfl', actual, targets, indices)
    loss = criterion.loss_labels_vfl(dict(actual, pred_logits=proxy), targets, indices,
                                     normalizer, **loss_meta)['loss_vfl']
    return loss * criterion.weight_dict['loss_vfl'], proxy


def check_point_sampling(capture, candidates, enabled):
    stats = capture.statistics()
    expected = candidates if enabled else 0
    if (stats['pool_candidates'] != candidates or stats['point_samples'] != expected
            or stats['original_projection_calls'] != 1
            or stats['extra_grid_sample_calls'] != int(enabled)):
        raise RuntimeError('Expected one original C projection and one extra point per candidate only when enabled')
    if any(not math.isfinite(float(value)) for value in stats.values()):
        raise RuntimeError('Nonfinite point-information statistics')
    return stats


def initial_prediction_check(models, heads, captures, loader, device):
    images = next(iter(loader))[0].to(device)
    first, reports = None, {}
    for arm in ARMS:
        heads[arm].enabled = False
        original, _ = detector_forward(models[arm], images, inspect=True)
        native = capture_native(captures[arm])
        original_selected = captures[arm].pool['selected_local']
        off_points = check_point_sampling(captures[arm], images.shape[0]*1200, enabled=False)
        heads[arm].enabled = True
        enabled, execution = detector_forward(models[arm], images, inspect=True)
        check_native_exact(native, captures[arm])
        on_points = check_point_sampling(captures[arm], images.shape[0]*1200, enabled=True)
        if (not torch.equal(original_selected, captures[arm].pool['selected_local'])
                or any(not torch.equal(original[key], enabled[key]) for key in ('pred_logits', 'pred_boxes'))):
            raise RuntimeError('Zero head must exactly reproduce original selection and predictions')
        if first is not None and any(not torch.equal(first[key], enabled[key]) for key in ('pred_logits', 'pred_boxes')):
            raise RuntimeError('Initial paired predictions differ')
        first = enabled
        reports[arm] = dict(on_off_predictions_exact=True, original_pool_and_evidence_exact=True, execution=execution,
                            off_point_statistics=off_points, on_point_statistics=on_points)
    return dict(pair_predictions_exact=True, arms=reports)


def train_batch(models, heads, captures, parallel, criterion, optimizers, images, targets, step, inspect):
    normalizer = images.new_tensor(sum(len(target['labels']) for target in targets))
    torch.distributed.all_reduce(normalizer)
    normalizer = float((normalizer/dist_utils.get_world_size()).clamp(min=1))
    rng = capture_torch_rng()
    rows, first_native, first_matching, first_prediction = {}, None, None, None
    for arm in ARMS:
        if arm == ARMS[1]:
            restore_torch_rng(rng)
        optimizers[arm].zero_grad(set_to_none=True)
        output, execution = detector_forward(models[arm], images, inspect)
        capture, pool = captures[arm], captures[arm].pool
        if pool['logits'].shape[1:] != (1200, 10) or pool['selected_local'].shape[1:] != (300,):
            raise RuntimeError('Expected full VisDrone C pool1200 and query300')
        if first_native is None:
            first_native = capture_native(capture)
            first_prediction = output
        else:
            check_native_exact(first_native, capture)
            if step == 0 and any(not torch.equal(first_prediction[key], output[key])
                                 for key in ('pred_logits', 'pred_boxes')):
                raise RuntimeError('Zero-head paired training predictions differ')
        with torch.no_grad():
            indices = criterion.matcher(dict(pred_logits=pool['logits'], pred_boxes=pool['boxes']), targets)['indices']
        if first_matching is None:
            first_matching = indices
        elif any(not torch.equal(a, b) for left, right in zip(first_matching, indices) for a, b in zip(left, right)):
            raise RuntimeError('Identical original-pool supervision must retain the same Hungarian matches')
        inputs = capture.inputs()
        if len(inputs) != 4 or any(value.requires_grad for value in inputs):
            raise RuntimeError('Point-information head requires four detached inputs')
        live_scores = parallel[arm](*inputs)
        loss, proxy = pool_supervision(criterion, pool, targets, indices, live_scores, normalizer)
        if capture.pool is not pool:
            raise RuntimeError('Shadow head overwrote actual frontend capture')
        score_error = float((live_scores.detach()-pool['selection_scores']).abs().max())
        proxy_error = float((proxy.detach().amax(-1)-pool['selection_scores']).abs().max())
        if score_error > 1e-6 or proxy_error > 1e-6:
            raise RuntimeError('Shadow scores or proxy maxima disagree with actual selection scores')
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('Nonfinite original proxy VFL loss')
        inspection = None
        if inspect:
            gradient = torch.autograd.grad(loss, live_scores, retain_graph=True)[0].detach()
            if not bool(torch.isfinite(gradient).all()):
                raise RuntimeError('Nonfinite selection-score gradient')
            squared_norm = gradient.square().sum()
            torch.distributed.all_reduce(squared_norm)
            if not float(squared_norm) > 0:
                raise RuntimeError('Original proxy VFL has no global scalar-score gradient')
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
                raise RuntimeError('Point-information head gradients differ across ranks')
            check_trainable(models, heads)
        norm = float(torch.nn.utils.clip_grad_norm_(heads[arm].parameters(), 1.))
        if not math.isfinite(norm):
            raise RuntimeError('Nonfinite FP32 gradient norm')
        local_point = check_point_sampling(capture, pool['logits'].shape[0]*1200, enabled=True)
        point_values = images.new_tensor(list(local_point.values()), dtype=torch.float64)
        torch.distributed.all_reduce(point_values)
        sum_fields = ('anchor_to_coarse_distance_sum', 'point_feature_l2_sum')
        global_point = {key: float(value) if key in sum_fields else int(value)
                        for key, value in zip(local_point, point_values)}
        candidate_count = global_point['pool_candidates']
        global_point.update(
            anchor_to_coarse_distance_mean_pixels=global_point['anchor_to_coarse_distance_sum']/candidate_count,
            point_feature_l2_mean=global_point['point_feature_l2_sum']/candidate_count)
        count = sum(len(source) for source, _ in indices)
        statistics = images.new_tensor([float(loss.detach()), pool['logits'].shape[0]*1200, count])
        torch.distributed.all_reduce(statistics)
        residual = live_scores.detach()-pool['logits'].amax(-1)
        rows[arm] = dict(loss=float(loss.detach()), global_mean_loss=float(statistics[0]/dist_utils.get_world_size()),
            gt_normalizer=normalizer, local_pool_candidates=pool['logits'].shape[0]*1200,
            global_pool_candidates=int(statistics[1]), local_matched_candidates=count,
            global_matched_candidates=int(statistics[2]), global_unmatched_candidates=int(statistics[1]-statistics[2]),
            supervised_dimensions=10, objective='original_full_pool_proxy_vfl_only',
            local_point_statistics=local_point, global_point_statistics=global_point,
            selection_score_gradient=inspection, preclip_norm=norm, gradient_sync_max_abs=sync_error,
            actual_shadow_score_max_abs_error=score_error, proxy_max_vs_actual_score_max_abs_error=proxy_error,
            residual_abs_mean=float(residual.abs().mean()), residual_abs_max=float(residual.abs().max()),
            original_pool_classes_boxes_memory_and_evidence_exact=True, original_pool_hungarian_exact=True,
            optimizer_updated=True, execution=execution, **gradient_report)
        after = capture_torch_rng()
        if arm == ARMS[0]:
            first_after = after
        elif not same_torch_rng(first_after, after):
            raise RuntimeError('Paired execution consumed different Torch RNG trajectories')
    if step == 0 and rows[ARMS[0]]['loss'] != rows[ARMS[1]]['loss']:
        raise RuntimeError('Identical zero-head predictions must have the same original proxy VFL')
    for optimizer in optimizers.values():
        optimizer.step()
    return rows


def evaluate_arm(cfg, model, head, criterion, loader, device, arm):
    result = evaluate_model(cfg, model, criterion, loader, device, DATA_EPOCH)
    result.update(arm=arm, scoring_intervention=head.enabled, original_detector_frozen=True,
        original_c_scoring_frozen=True, head_parameters=HEAD_PARAMETERS,
        original_pool_class_logits_unchanged=True, center_information_head_enabled=head.enabled)
    return result


def save_evaluation(cfg, models, heads, criterion, optimizers, loader, device, output, step, metadata):
    results = {arm: evaluate_arm(cfg, models[arm], heads[arm], criterion, loader, device, arm) for arm in ARMS}
    comparison = dict(step=step, cases=results,
        center_minus_anchor_points=[100*(a-b) for a, b in
            zip(results[ARMS[1]]['metrics12'], results[ARMS[0]]['metrics12'])],
        delta_initial_points={arm: [100*(a-b) for a, b in
            zip(results[arm]['metrics12'], metadata['expected_metrics'])] for arm in ARMS})
    if dist_utils.is_main_process():
        write_json(output/f'comparison_step_{step:03d}.json', comparison)
        for arm in ARMS:
            torch.save(dict(head={key: value.detach().cpu() for key, value in heads[arm].state_dict().items()},
                head_mode='center_information', point_location=arm, optimizer=optimizers[arm].state_dict(), arm=arm, step=step, method=METHOD,
                source_checkpoint=metadata['checkpoint'], source_component='ema.module',
                initialization=metadata, metrics=results[arm], original_detector_frozen=True),
                output/f'{arm}_step_{step:03d}.pth')
        print(json.dumps(dict(step=step,
            center_minus_anchor_points=comparison['center_minus_anchor_points'],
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
                    head_context_module=str(ROOT/'tools/c_center_information.py'),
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
                try:
                    disabled[arm] = evaluate_arm(cfg, models[arm], heads[arm], criterion, val_loader, device, arm)
                    if disabled[arm]['metrics12'] != metadata['expected_metrics']:
                        raise RuntimeError(f'{arm}: head OFF must exactly restore all source metrics')
                    check_frozen_state(models[arm], frozen[arm])
                finally:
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
