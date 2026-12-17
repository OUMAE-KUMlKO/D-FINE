#!/usr/bin/env python3
"""Frozen-detector C-pool VFL comparison of stride4 versus pooled-stride8 evidence."""
import argparse
from contextlib import ExitStack
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from tools.c_fine_boundary_evidence import FineBoundaryResidual, FineBoundaryContext
from tools.train_c_quality_rank_head import (
    build_model, evaluate_model, wide_training_context, validate_cache_counts,
    snapshot_frozen_state, check_frozen_state, write_json,
)
from tools.train_g5_cache_adaptation_pair import capture_torch_rng, restore_torch_rng, same_torch_rng

METHOD = 'frozen_c_pool_vfl_fine_vs_pooled_stage0_boundary_evidence'
ARMS = ('coarse', 'fine')
STEPS, DATA_EPOCH, HEAD_PARAMETERS = 200, 85, 16416


def build_pair(args, device):
    cfg, model, metadata = build_model(args)
    if metadata['epoch'] != DATA_EPOCH or round(100*metadata['expected_metrics'][0], 6) != 30.354534:
        raise ValueError('Expected the original epoch86 best EMA with AP30.354534')
    models = dict(coarse=model, fine=copy.deepcopy(model))
    frozen = {arm: snapshot_frozen_state(current) for arm, current in models.items()}
    if any(not torch.equal(value, models['fine'].state_dict()[name])
           for name, value in models['coarse'].state_dict().items()):
        raise RuntimeError('Original paired detector states differ')
    torch.manual_seed(0)
    heads = dict(coarse=FineBoundaryResidual(coarse=True), fine=FineBoundaryResidual(coarse=False))
    heads['fine'].load_state_dict(heads['coarse'].state_dict(), strict=True)
    contexts = {}
    for arm in ARMS:
        models[arm].to(device).eval()
        heads[arm].to(device).float().eval()
        if sum(parameter.numel() for parameter in heads[arm].parameters()) != HEAD_PARAMETERS:
            raise RuntimeError('Expected the same 16,416-parameter head in each arm')
        contexts[arm] = FineBoundaryContext(models[arm], heads[arm])
    criterion = cfg.criterion.to(device).eval()
    if ('vfl' not in criterion.losses or criterion.weight_dict.get('loss_ddf', 0.) != 0.
            or criterion.weight_dict['loss_vfl'] <= 0):
        raise ValueError('Original encoder VFL and disabled DDF are required')
    metadata.update(method=METHOD, seed=0, attempted_steps=STEPS, data_epoch=DATA_EPOCH,
        arms=dict(coarse='stage0 stride4 feature averaged 2x2 before sampling at stride8',
                  fine='stage0 stride4 feature sampled directly at stride4'),
        head_parameters=HEAD_PARAMETERS, initial_head_states_exact=True,
        original_detector_frozen=True, original_batchnorm_frozen=True,
        initialization_component='ema.module', evaluation_component='model', new_ema=False,
        detector_mode='FP32 eval/no_grad; only the registered fine-evidence head has gradients',
        supervision='original C pool1200 Hungarian and VFL; no final300 quality targets',
        num_gt_normalization='all-rank mean GT count, clamped to at least one',
        vfl_alpha=criterion.alpha, vfl_gamma=criterion.gamma,
        vfl_weight=criterion.weight_dict['loss_vfl'], boxes_weight_format=criterion.boxes_weight_format,
        optimizer='AdamW', lr=1e-3, weight_decay=0., clip_grad_norm=1., dtype='float32',
        train_batch_size=16, val_batch_size=32, image_size=[640, 640],
        num_queries=300, candidate_pool=1200, g5_layers=6, ddf_weight=0.,
        q_sampling_and_content_enabled=True, original_q_g5_interfaces_preserved=True,
        preflight_updates_discarded=True, checkpoint_payload='head/optimizer plus original checkpoint reference')
    return cfg, models, heads, contexts, criterion, frozen, metadata


def check_trainable_parameters(models, heads):
    for arm in ARMS:
        head_ids = {id(parameter) for parameter in heads[arm].parameters()}
        trainable = {id(parameter) for parameter in models[arm].parameters() if parameter.requires_grad}
        if trainable != head_ids or models[arm].frontend.fine_evidence_head is not heads[arm]:
            raise RuntimeError('Only the registered fine-evidence head may be trainable')
        if any(module.training for module in models[arm].modules()
               if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)):
            raise RuntimeError('Original BatchNorm must stay in evaluation mode')
    if any(first is second for first, second in zip(heads['coarse'].parameters(), heads['fine'].parameters())):
        raise RuntimeError('The paired heads must not share parameters')


def detector_forward(model, images, inspect=False):
    with torch.no_grad(), wide_training_context(model, checkpoint_encoding=False) as execution:
        output = model(images)
        stats = model.boundary_content.last_stats
        if (not model.first_sampling_enabled or not stats['enabled'] or not stats['dn_exact']
                or stats['dn_queries'] != 0 or output['pred_boxes'].shape[1:] != (300, 4)):
            raise RuntimeError('Original Q and the 300-query evaluation interface must remain active')
        report = validate_cache_counts(execution.report()) if inspect else None
    return output, report


def initial_prediction_check(models, contexts, loader, device):
    images = next(iter(loader))[0].to(device)
    original = None
    reports = {}
    for arm in ARMS:
        contexts[arm].enabled = False
        disabled, _ = detector_forward(models[arm], images, inspect=True)
        contexts[arm].enabled = True
        enabled, report = detector_forward(models[arm], images, inspect=True)
        if not all(torch.equal(disabled[key], enabled[key]) for key in ('pred_logits', 'pred_boxes')):
            raise RuntimeError(f'{arm}: zero-initialized evidence changed actual predictions')
        if original is not None and not all(torch.equal(original[key], enabled[key])
                                            for key in ('pred_logits', 'pred_boxes')):
            raise RuntimeError('Initially identical heads must give identical paired predictions')
        original = {key: enabled[key].detach().clone() for key in ('pred_logits', 'pred_boxes')}
        reports[arm] = dict(on_off_predictions_exact=True, execution=report)
    return dict(pair_predictions_exact=True, arms=reports)


def evaluate_arm(cfg, model, criterion, loader, device, context, arm):
    result = evaluate_model(cfg, model, criterion, loader, device, DATA_EPOCH)
    result.update(scoring_intervention=context.enabled, evidence_arm=arm,
                  original_detector_frozen=True, trainable_parameters=HEAD_PARAMETERS)
    return result


def train_batch(models, heads, contexts, parallel, criterion, optimizers, images, targets, step, inspect):
    normalizer = images.new_tensor(sum(len(target['labels']) for target in targets))
    torch.distributed.all_reduce(normalizer)
    normalizer = float((normalizer/dist_utils.get_world_size()).clamp(min=1))
    rng = capture_torch_rng()
    rows, first_pool = {}, None
    for arm in ARMS:
        if arm == 'fine':
            restore_torch_rng(rng)
        optimizer, head, context = optimizers[arm], heads[arm], contexts[arm]
        optimizer.zero_grad(set_to_none=True)
        output, execution = detector_forward(models[arm], images, inspect)
        pool = context.pool
        if pool['logits'].shape[:2] != (images.shape[0], 1200) or pool['boxes'].shape[1:] != (1200, 4):
            raise RuntimeError('Training targets must use the original 1200-candidate C pool')
        if first_pool is None:
            first_pool = {key: pool[key].detach() for key in ('base_logits', 'boxes')}
        elif any(not torch.equal(first_pool[key], pool[key]) for key in first_pool):
            raise RuntimeError('Fine/coarse evidence must not change native candidates or their boxes')
        actual = dict(pred_logits=pool['logits'].detach(), pred_boxes=pool['boxes'].detach())
        with torch.no_grad():
            indices = criterion.matcher(actual, targets)['indices']
            loss_meta = criterion.get_loss_meta_info('vfl', actual, targets, indices)
        inputs = context.inputs()
        if any(value.requires_grad for value in inputs):
            raise RuntimeError('The evidence head must receive detached original feature/grid/valid inputs')
        residual = parallel[arm](*inputs)
        logits = context.classify(residual)
        error = float((logits.detach()-actual['pred_logits']).abs().max())
        if not torch.allclose(logits.detach(), actual['pred_logits'], rtol=1e-6, atol=1e-6):
            raise RuntimeError('Recomputed C logits differ from the logits actually used for query selection')
        unweighted = criterion.loss_labels_vfl(dict(actual, pred_logits=logits), targets,
                                              indices, normalizer, **loss_meta)['loss_vfl']
        loss = unweighted * criterion.weight_dict['loss_vfl']
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('Nonfinite original C-pool VFL')
        loss.backward()
        if any(parameter.grad is None for parameter in head.parameters()):
            raise RuntimeError('Every head parameter must participate in the evidence path')
        gradients = torch.cat([parameter.grad.flatten() for parameter in head.parameters()])
        if not bool(torch.isfinite(gradients).all()) or not float(gradients.norm()) > 0:
            raise RuntimeError('Evidence-head gradients must be finite and nonzero')
        readout_norm = float(torch.cat([parameter.grad.flatten() for parameter in head.readout.parameters()]).norm())
        projection_norm = float(head.projection.weight.grad.norm())
        if not readout_norm > 0 or (step > 0 and not projection_norm > 0):
            raise RuntimeError('Readout needs a gradient immediately and projection after the first update')
        sync_error = None
        if inspect:
            average = gradients.clone()
            torch.distributed.all_reduce(average)
            average.div_(dist_utils.get_world_size())
            sync_error = float((gradients-average).abs().max())
            if not torch.allclose(gradients, average, rtol=1e-5, atol=1e-7):
                raise RuntimeError('Evidence-head gradients are not synchronized across ranks')
        if any(parameter.grad is not None for parameter in models[arm].parameters() if not parameter.requires_grad):
            raise RuntimeError('An original frozen detector parameter received a gradient')
        norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.))
        if not math.isfinite(norm):
            raise RuntimeError('Nonfinite FP32 evidence-head gradient norm')
        optimizer.step()
        rows[arm] = dict(loss=float(loss.detach()), unweighted_vfl=float(unweighted.detach()),
            gt_normalizer=normalizer, matched_candidates=sum(len(src) for src, _ in indices),
            preclip_norm=norm, projection_gradient_norm=projection_norm, readout_gradient_norm=readout_norm,
            selection_logit_max_abs_error=error, residual_abs_mean=float(residual.detach().abs().mean()),
            gradient_sync_max_abs=sync_error, execution=execution)
        after = capture_torch_rng()
        if arm == 'coarse':
            coarse_after = after
        elif not same_torch_rng(coarse_after, after):
            raise RuntimeError('Paired execution consumed different RNG trajectories')
        del output, logits, residual, loss, unweighted
    return rows


def save_evaluation(cfg, models, heads, contexts, criterion, optimizers, loader, device, output, step, metadata):
    results = {arm: evaluate_arm(cfg, models[arm], criterion, loader, device, contexts[arm], arm)
               for arm in ARMS}
    comparison = dict(step=step, cases=results,
        fine_minus_coarse_points=[100*(a-b) for a, b in zip(results['fine']['metrics12'], results['coarse']['metrics12'])],
        delta_initial_points={arm: [100*(a-b) for a, b in zip(results[arm]['metrics12'], metadata['expected_metrics'])]
                              for arm in ARMS})
    if dist_utils.is_main_process():
        write_json(output/f'comparison_step_{step:03d}.json', comparison)
        for arm in ARMS:
            torch.save(dict(head={key: value.detach().cpu() for key, value in heads[arm].state_dict().items()},
                optimizer=optimizers[arm].state_dict(), arm=arm, coarse=arm == 'coarse', step=step,
                source_checkpoint=metadata['checkpoint'], source_component='ema.module',
                initialization=metadata, metrics=results[arm], original_detector_frozen=True),
                output/f'{arm}_step_{step:03d}.pth')
        print(json.dumps(dict(step=step, fine_minus_coarse_points=comparison['fine_minus_coarse_points'],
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
                    or metadata['head_parameters'] != HEAD_PARAMETERS
                    or metadata['attempted_steps'] != STEPS or (output/'training_started.json').exists()):
                raise ValueError('Training requires this experiment\'s passed preflight and fresh output')
    torch.distributed.barrier()
    cfg, models, heads, contexts, criterion, frozen, metadata = build_pair(args, device)
    val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    val_loader.generator = torch.Generator().manual_seed(100000+rank)
    attempts = 2 if args.phase == 'preflight' else STEPS
    with ExitStack() as stack:
        for context in contexts.values():
            stack.enter_context(context)
        check_trainable_parameters(models, heads)
        initial = None
        if args.phase == 'preflight':
            initial_check = initial_prediction_check(models, contexts, val_loader, device)
            initial = {arm: evaluate_arm(cfg, models[arm], criterion, val_loader, device, contexts[arm], arm)
                       for arm in ARMS}
            if any(case['metrics12'] != metadata['expected_metrics'] for case in initial.values()):
                raise RuntimeError('Both zero-initialized heads must exactly reproduce all twelve original metrics')
            if rank == 0:
                write_json(output/'initial_evaluation.json', dict(cases=initial, max_abs_deviation=0., **initial_check))
                write_json(output/'settings.json', metadata)
                write_json(output/'source.json', dict(source=str(ROOT), entry=str(Path(__file__).resolve()),
                    module=str(ROOT/'tools/c_fine_boundary_evidence.py'), config=metadata['config'],
                    checkpoint=metadata['checkpoint'], reference=str(args.reference.resolve())))
        parallel = {arm: torch.nn.parallel.DistributedDataParallel(heads[arm], device_ids=[device.index],
                    broadcast_buffers=False) for arm in ARMS}
        optimizers = {arm: torch.optim.AdamW(heads[arm].parameters(), lr=1e-3,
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
        start = time.monotonic()
        if rank == 0 and args.phase == 'train':
            write_json(output/'training_started.json', metadata)
        for step in range(attempts):
            images, targets = next(iterator)
            if tuple(images.shape[-2:]) != (640, 640):
                raise RuntimeError('This short pair requires the existing fixed640 late-stage augmentation')
            traces.append([int(target['image_id']) for target in targets])
            images = images.to(device)
            targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                        for key, value in target.items()} for target in targets]
            rows = train_batch(models, heads, contexts, parallel, criterion, optimizers,
                               images, targets, step, inspect=args.phase == 'preflight')
            row = dict(step=step+1, successful_updates=step+1, skipped_updates=0, arms=rows,
                       paired_random_trajectory_exact=True, elapsed_seconds=time.monotonic()-start)
            if args.phase == 'preflight':
                checks.append(row)
            if rank == 0:
                with (output/f'{args.phase}_metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                if step == 0 or (step+1) % 20 == 0:
                    print(json.dumps(dict(phase=args.phase, step=step+1,
                        losses={arm: rows[arm]['loss'] for arm in ARMS}, elapsed_seconds=row['elapsed_seconds'])), flush=True)
            del images, targets
            if args.phase == 'train' and step+1 in (100, 200):
                evaluations[str(step+1)] = save_evaluation(cfg, models, heads, contexts, criterion,
                    optimizers, val_loader, device, output, step+1, metadata)
        for arm in ARMS:
            check_frozen_state(models[arm], frozen[arm])
        check_trainable_parameters(models, heads)
        local = dict(rank=rank, successful_updates=attempts, skipped_updates=0,
            original_parameters_and_buffers_exact=True, records=checks, input_trace=traces)
        gathered = dist_utils.all_gather(local)
        if args.phase == 'train':
            disabled = {}
            for arm in ARMS:
                contexts[arm].enabled = False
                try:
                    disabled[arm] = evaluate_arm(cfg, models[arm], criterion, val_loader, device, contexts[arm], arm)
                    if disabled[arm]['metrics12'] != metadata['expected_metrics']:
                        raise RuntimeError(f'{arm}: OFF must exactly reproduce all original twelve metrics')
                    check_frozen_state(models[arm], frozen[arm])
                finally:
                    contexts[arm].enabled = True
            if rank == 0:
                write_json(output/'off_evaluation.json', dict(cases=disabled, original_metrics_exact=True))
                write_json(output/'final_comparison.json', dict(passed=True, initialization=metadata,
                    evaluations=evaluations, off=disabled, off_metrics_exact=True, frozen_state_exact=True,
                    successful_updates=attempts, skipped_updates=0, elapsed_seconds=time.monotonic()-start))
        if rank == 0:
            write_json(output/f'{args.phase}.json', dict(passed=True, phase=args.phase, initialization=metadata,
                ranks=gathered, successful_updates=attempts, skipped_updates=0,
                preflight_updates_discarded=args.phase == 'preflight', frozen_state_exact=True,
                elapsed_seconds=time.monotonic()-start))
            print(json.dumps(dict(phase=args.phase, passed=True, successful_updates=attempts)), flush=True)
    dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--phase', choices=('preflight', 'train'), required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
