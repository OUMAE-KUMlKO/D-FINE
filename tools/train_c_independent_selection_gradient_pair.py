#!/usr/bin/env python3
"""Frozen detector, identical heads: pool proxy VFL versus direct local task gradient."""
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
from tools.c_independent_selection_gradient import (
    install_independent_selection_head, IndependentSelectionGradientContext,
)
from tools.c_selection_gradient_probe import dynamic_final_loss
from tools.train_c_independent_missed_ranking_pair import head_gradient_report
from tools.train_c_local_selection_gradient_pair import model_forward, suspended
from tools.train_c_quality_rank_head import (
    build_model, evaluate_model, snapshot_frozen_state, check_frozen_state, write_json,
)
from tools.train_g5_cache_adaptation_pair import capture_torch_rng, restore_torch_rng, same_torch_rng

METHOD = 'frozen_original_independent_pool_proxy_vfl_vs_direct_local_task_gradient'
ARMS = ('control', 'task_gradient')
STEPS, DATA_EPOCH, PARAMETERS = 200, 85, 9281
LR = 1e-3


def check_trainable(models, heads):
    for arm in ARMS:
        model = models[arm]
        if ({id(p) for p in model.parameters() if p.requires_grad} != {id(p) for p in heads[arm].parameters()}
                or model.frontend.quality_rank_head is not heads[arm]):
            raise RuntimeError('Only the independent9,281-parameter head may train')
        if any(module.training for module in model.modules()
               if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)):
            raise RuntimeError('Original BN must remain frozen')
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise RuntimeError('An original frozen parameter received a gradient')
    if {id(p) for p in heads[ARMS[0]].parameters()} & {id(p) for p in heads[ARMS[1]].parameters()}:
        raise RuntimeError('Paired heads must not share parameters')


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
    models = {ARMS[0]: model, ARMS[1]: copy.deepcopy(model)}
    if any(not torch.equal(value, models[ARMS[1]].state_dict()[name]) for name, value in model.state_dict().items()):
        raise RuntimeError('Original paired detectors differ')
    frozen = {arm: snapshot_frozen_state(current) for arm, current in models.items()}
    heads = {}
    torch.manual_seed(0)
    for arm in ARMS:
        heads[arm] = install_independent_selection_head(models[arm].to(device).eval()).float().eval()
        if heads[arm].mode != 'joint_mlp' or sum(p.numel() for p in heads[arm].parameters()) != PARAMETERS:
            raise RuntimeError('Expected existing joint_mlp9,281 head')
    heads[ARMS[1]].load_state_dict(heads[ARMS[0]].state_dict(), strict=True)
    if any(torch.count_nonzero(p) for p in heads[ARMS[0]].projection[-1].parameters()):
        raise RuntimeError('Head readout must start at exact zero')
    criterion = cfg.criterion.to(device).eval()
    if (criterion.boxes_weight_format is not None or criterion.alpha != .75 or criterion.gamma != 2.
            or 'vfl' not in criterion.losses or criterion.weight_dict.get('loss_ddf', 0.) != 0.
            or any(criterion.weight_dict.get(name) != weight for name, weight in
                   (('loss_vfl', 1.), ('loss_bbox', 5.), ('loss_giou', 2.)))):
        raise ValueError('Expected original VFL/final loss protocol and DDFoff')
    metadata.update(method=METHOD, seed=0, data_epoch=DATA_EPOCH, attempted_steps=STEPS,
        arms=dict(control='full original-pool proxy VFL only',
                  task_gradient='direct final VFL+5L1+2GIoU only; no pool loss'),
        head_parameters=PARAMETERS, new_parameters=PARAMETERS, head_mode='joint_mlp',
        paired_initialization_exact=True, readout_initialization='zero',
        original_detector_and_c_frozen=True, original_batchnorm_frozen=True,
        inputs='detached original Cmax, fused32 evidence and normalized encoder memory256',
        actual_selection='original Cmax plus independent scalar residual', original_c_class_logits_unchanged=True,
        pair_rule='actual score cutoff rank300; unselected same original-C-class max coarseIoU; requireIoU>0',
        pair_ties='actual stable selection-score order', gt_free_pair_selection=True,
        bridge='shared sigmoid(score_in-score_out)-detach on content/ref/Q evidence; hard values unchanged',
        candidate_values_detached=True, original_decoder_g5_detaches_preserved=True,
        supervision='control original-pool Hungarian proxy VFL; task dynamic final Hungarian three losses',
        final_quality_label_regression=False, task_pool_loss_weight=0., task_outer_weight=1.,
        gt_normalization='same all-rank mean GT count clamped to one',
        global_no_pair_behavior='task zero backward for DDP but no optimizer step; control still updates',
        gradient_inspection='live selection scores and combined head parameters; no cross-shape logit norm comparison',
        additional_image_sampling=False, optimizer='AdamW', lr=LR, weight_decay=0., clip_grad_norm=1.,
        dtype='float32', train_batch_size=16, val_batch_size=32, image_size=[640, 640],
        candidate_pool=1200, num_queries=300, g5_layers=6, ddf_weight=0., new_ema=False,
        initialization_component='ema.module', preflight_steps=2, preflight_updates_discarded=True,
        evaluation_steps=[100, 200], inference_evaluation='remove bridge/shadow hooks, retain independent head',
        head_off='remove bridge and disable head; original frozen model must reproduce source12 metrics',
        checkpoint_payload='head and optimizer plus original source reference',
        interpretation='Direct task-gradient route, not final-quality labels. Different objectives have different '
            'loss scales; no claim from loss-value comparison or from prior24976 alone.',
        further_confirmation_rule='consistent positive AP/APs at100/200 versus source and control; '
            'approximately+0.15AP/+0.10APs versus source before further confirmation')
    check_trainable(models, heads)
    return cfg, models, heads, criterion, frozen, metadata


def fixed_inputs(context):
    return dict({name: context.original_pool[name] for name in
                 ('ids', 'base_logits', 'logits', 'boxes', 'memory', 'coarse_unact')},
                raw_evidence=context.raw_evidence, fused_evidence=context.fused_evidence)


def check_fixed_inputs(expected, context):
    actual = fixed_inputs(context)
    for name, value in expected.items():
        if not torch.equal(value, actual[name]):
            raise RuntimeError(f'Frozen original C input changed: {name}')


def apply_updates(optimizers, active):
    for arm in ARMS:
        if active[arm]:
            optimizers[arm].step()


def same_weight_bridge_check(models, heads, loader, device, check_pair=False):
    images = next(iter(loader))[0].to(device)
    first, reports = None, {}
    for arm in ARMS:
        with IndependentSelectionGradientContext(models[arm], heads[arm], enabled=False) as context:
            off, first_count = model_forward(models[arm], images, True)
            original = fixed_inputs(context)
            selected = context.original_pool['selected_local']
            context.enabled = True
            on, second_count = model_forward(models[arm], images, True)
            check_fixed_inputs(original, context)
            if (not torch.equal(selected, context.original_pool['selected_local'])
                    or any(not torch.equal(off[key], on[key]) for key in ('pred_logits', 'pred_boxes'))):
                raise RuntimeError('Same-current-head bridge ON/OFF changed predictions')
            if check_pair and first is not None and any(not torch.equal(first[key], on[key])
                                                         for key in ('pred_logits', 'pred_boxes')):
                raise RuntimeError('Initial paired predictions differ')
            first = {key: value.detach() for key, value in on.items() if key in ('pred_logits', 'pred_boxes')}
            reports[arm] = dict(on_off_predictions_exact=True, original_inputs_exact=True,
                shadow_max_abs_error=context.shadow_max_abs_error,
                execution=dict(off=first_count, on=second_count))
    return dict(arms=reports, same_current_head_weights=True, pair_predictions_checked=check_pair)


def train_batch(models, heads, contexts, criterion, optimizers, images, targets, step, updates, inspect):
    normalizer = images.new_tensor(sum(len(target['labels']) for target in targets))
    torch.distributed.all_reduce(normalizer)
    normalizer = float((normalizer/dist_utils.get_world_size()).clamp_min(1))
    rng = capture_torch_rng()
    rows, active, first_inputs, first_prediction = {}, {}, None, None
    for arm in ARMS:
        if arm == ARMS[1]:
            restore_torch_rng(rng)
        optimizers[arm].zero_grad(set_to_none=True)
        output, execution = model_forward(models[arm], images, inspect)
        context = contexts[arm]
        pool, scores = context.original_pool, context.live_scores
        if pool['logits'].shape[1:] != (1200, 10) or scores.shape != pool['logits'].shape[:2]:
            raise RuntimeError('Expected full1200-pool VisDrone logits and scalar selection scores')
        if any(value.requires_grad for value in context.inputs()):
            raise RuntimeError('Independent-head inputs must remain detached')
        if first_inputs is None:
            first_inputs = fixed_inputs(context)
            first_prediction = {key: value.detach() for key, value in output.items()
                                if key in ('pred_logits', 'pred_boxes')}
        else:
            check_fixed_inputs(first_inputs, context)
            if step == 0 and any(not torch.equal(first_prediction[key], output[key])
                                 for key in ('pred_logits', 'pred_boxes')):
                raise RuntimeError('Initial paired training predictions differ')
        score_error = float((scores.detach()-pool['selection_scores']).abs().max())
        proxy_error = float((context.proxy_logits.detach().amax(-1)-pool['selection_scores']).abs().max())
        if score_error > 1e-6 or proxy_error > 1e-6:
            raise RuntimeError('Actual scores, shadow scores and proxy maxima must agree')
        local_pairs = int(context.pairs['batch_indices'].numel())
        global_pairs = images.new_tensor(local_pairs)
        torch.distributed.all_reduce(global_pairs)
        active[arm] = arm == 'control' or int(global_pairs) > 0
        components = {}
        if arm == 'control':
            actual = dict(pred_logits=pool['logits'], pred_boxes=pool['boxes'])
            with torch.no_grad():
                indices = criterion.matcher(actual, targets)['indices']
                loss_meta = criterion.get_loss_meta_info('vfl', actual, targets, indices)
            loss = criterion.loss_labels_vfl(dict(actual, pred_logits=context.proxy_logits), targets,
                indices, normalizer, **loss_meta)['loss_vfl'] * criterion.weight_dict['loss_vfl']
        else:
            final_losses, _ = dynamic_final_loss(output, targets, criterion, normalizer)
            loss = final_losses['total'] + context.zero
            components = {key: float(final_losses[key].detach()) for key in ('loss_vfl', 'loss_bbox', 'loss_giou')}
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('Nonfinite objective')
        inspection = None
        if inspect:
            gradient = torch.autograd.grad(loss, scores, retain_graph=True)[0].detach()
            if not bool(torch.isfinite(gradient).all()):
                raise RuntimeError('Nonfinite gradient at live selection scores')
            if arm == 'task_gradient' and not local_pairs and float(gradient.abs().max()) != 0.:
                raise RuntimeError('No local pair must produce zero local task-score gradient')
            square_norm = gradient.square().sum()
            torch.distributed.all_reduce(square_norm)
            if active[arm] and not float(square_norm) > 0:
                raise RuntimeError('Active supervision must produce nonzero global selection-score gradient')
            inspection = dict(scope='live selection scores, not original class logits or parameter gradients',
                local_norm=float(gradient.norm()), global_norm=float(square_norm.sqrt()))
        # Consume even an empty task DDP graph; skip only its optimizer update.
        loss.backward()
        if active[arm]:
            gradient, gradient_report = head_gradient_report(heads[arm], updates[arm])
        else:
            if any(parameter.grad is None for parameter in heads[arm].parameters()):
                raise RuntimeError('Empty task requires a zero path through every DDP parameter')
            gradient = torch.cat([parameter.grad.flatten() for parameter in heads[arm].parameters()])
            if not bool(torch.isfinite(gradient).all()) or float(gradient.abs().max()) != 0.:
                raise RuntimeError('Globally empty task must have exactly zero head gradients')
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
        rows[arm] = dict(loss=float(loss.detach()), global_mean_loss=float(average_loss),
            objective='pool_proxy_vfl' if arm == 'control' else 'final_direct_task_only',
            final_components=components, gt_normalizer=normalizer, local_eligible_pairs=local_pairs,
            global_eligible_pairs=int(global_pairs), optimizer_updated=active[arm],
            skip_reason=None if active[arm] else 'global_zero_local_pairs',
            selection_score_gradient=inspection, combined_head_parameter_gradient_norm=float(gradient.norm()),
            preclip_norm=norm, gradient_sync_max_abs=sync_error, shadow_max_abs_error=score_error,
            proxy_max_vs_actual_score_max_abs_error=proxy_error,
            residual_abs_mean=float(residual.abs().mean()), residual_abs_max=float(residual.abs().max()),
            original_c_logits_boxes_memory_and_evidence_exact=True, execution=execution, **gradient_report)
        after = capture_torch_rng()
        if arm == ARMS[0]:
            first_after = after
        elif not same_torch_rng(first_after, after):
            raise RuntimeError('Paired execution consumed different RNG trajectories')
    apply_updates(optimizers, active)
    return rows


def save_evaluation(cfg, models, heads, criterion, optimizers, loader, device, output, step, metadata, updates, skipped):
    cases = {arm: evaluate_model(cfg, model, criterion, loader, device, DATA_EPOCH) for arm, model in models.items()}
    comparison = dict(step=step, cases=cases, successful_updates=dict(updates), skipped_updates=dict(skipped),
        task_gradient_minus_control_points=[100*(a-b) for a, b in
            zip(cases['task_gradient']['metrics12'], cases['control']['metrics12'])],
        delta_initial_points={arm: [100*(a-b) for a, b in
            zip(cases[arm]['metrics12'], metadata['expected_metrics'])] for arm in ARMS})
    if dist_utils.is_main_process():
        write_json(output/f'comparison_step_{step:03d}.json', comparison)
        for arm in ARMS:
            torch.save(dict(head={key: value.detach().cpu() for key, value in heads[arm].state_dict().items()},
                head_mode='joint_mlp', optimizer=optimizers[arm].state_dict(), arm=arm, step=step, method=METHOD,
                successful_updates=updates[arm], skipped_updates=skipped[arm],
                source_checkpoint=metadata['checkpoint'], source_component='ema.module',
                initialization=metadata, metrics=cases[arm]), output/f'{arm}_step_{step:03d}.pth')
        print(json.dumps(dict(step=step, task_gradient_minus_control_points=
                              comparison['task_gradient_minus_control_points'], successful_updates=updates)), flush=True)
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
                raise ValueError('Training requires this experiment\'s passed preflight and fresh output')
    torch.distributed.barrier()
    cfg, models, heads, criterion, frozen, metadata = build_pair(args, device)
    val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    val_loader.generator = torch.Generator().manual_seed(100000+rank)
    if args.phase == 'preflight':
        initial = {arm: evaluate_model(cfg, models[arm], criterion, val_loader, device, DATA_EPOCH) for arm in ARMS}
        if any(case['metrics12'] != metadata['expected_metrics'] for case in initial.values()):
            raise RuntimeError('Zero heads must exactly reproduce all twelve source metrics')
        onoff = same_weight_bridge_check(models, heads, val_loader, device, check_pair=True)
        if rank == 0:
            write_json(output/'initial_evaluation.json', dict(cases=initial, source_metrics_exact=True, **onoff))
            write_json(output/'settings.json', metadata)
            write_json(output/'source.json', dict(source=str(ROOT), entry=str(Path(__file__).resolve()),
                module=str(ROOT/'tools/c_independent_selection_gradient.py'), config=metadata['config'],
                checkpoint=metadata['checkpoint'], reference=str(args.reference.resolve())))
    parallel = {arm: torch.nn.parallel.DistributedDataParallel(heads[arm], device_ids=[device.index],
                broadcast_buffers=False) for arm in ARMS}
    contexts = {arm: IndependentSelectionGradientContext(models[arm], parallel[arm], enabled=arm == 'task_gradient')
                for arm in ARMS}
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
            rows = train_batch(models, heads, contexts, criterion, optimizers, images, targets,
                               step, updates, inspect=args.phase == 'preflight')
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
                        skipped_updates=skipped, task_global_pairs=rows['task_gradient']['global_eligible_pairs'])), flush=True)
            del images, targets
            if args.phase == 'train' and step+1 in (100, 200):
                with suspended(contexts):
                    evaluations[str(step+1)] = save_evaluation(cfg, models, heads, criterion, optimizers,
                        val_loader, device, output, step+1, metadata, updates, skipped)
    for arm in ARMS:
        check_frozen_state(models[arm], frozen[arm])
    check_trainable(models, heads)
    same_weight = same_weight_bridge_check(models, heads, val_loader, device)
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
        original_parameters_and_all_buffers_exact=True, records=checks, input_trace=traces,
        same_weight_bridge_predictions=same_weight))
    if rank == 0:
        summary = dict(passed=True, phase=args.phase, initialization=metadata, ranks=gathered,
            attempted_steps=attempts, successful_updates=updates, skipped_updates=skipped,
            frozen_original_state_exact=True, same_weight_bridge_predictions_exact=True,
            preflight_updates_discarded=args.phase == 'preflight', elapsed_seconds=time.monotonic()-start)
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
