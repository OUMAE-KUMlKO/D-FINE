#!/usr/bin/env python3
"""Original C-pool VFL versus local hard-forward selection task gradients; short paired training."""
import argparse
from contextlib import ExitStack, contextmanager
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
from tools.c_local_selection_gradient import CScoreMLP, LocalSelectionGradientContext
from tools.c_selection_gradient_probe import dynamic_final_loss
from tools.train_c_quality_rank_head import (
    build_model, evaluate_model, wide_training_context, validate_cache_counts,
    snapshot_frozen_state, check_frozen_state, write_json,
)
from tools.train_g5_cache_adaptation_pair import capture_torch_rng, restore_torch_rng, same_torch_rng

METHOD = 'original_c_mlp_pool_vfl_vs_local_zero_forward_final_task_gradient'
ARMS = ('control', 'task_gradient')
WEIGHTS = dict(control=0., task_gradient=1.)
STEPS, DATA_EPOCH, PARAMETERS = 200, 85, 20832
LR = 1e-4
PREFIXES = ('frontend.boundary_encoder.', 'frontend.fusion.', 'frontend.delta_projection.')


def check_trainable(models, scorers):
    for arm in ARMS:
        model = models[arm]
        names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        active = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
        if (active != {id(parameter) for parameter in scorers[arm].parameters()}
                or not all(name.startswith(PREFIXES) for name in names) or len(model.state_dict()) != 1284):
            raise RuntimeError('Only original20,832 C-score parameters may be trainable')
        if any(module is scorers[arm] for module in model.modules()):
            raise RuntimeError('The external scorer must not be registered back on the detector')
        if any(module.training for module in model.modules()
               if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)):
            raise RuntimeError('All original BN must remain frozen')
        if any(parameter.grad is not None for parameter in model.parameters() if not parameter.requires_grad):
            raise RuntimeError('A frozen non-C parameter received a gradient')
    if ({id(parameter) for parameter in scorers[ARMS[0]].parameters()}
            & {id(parameter) for parameter in scorers[ARMS[1]].parameters()}):
        raise RuntimeError('Paired scorers must not share parameters')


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
        raise RuntimeError('Initial paired model states differ')
    scorers, frozen = {}, {}
    for arm in ARMS:
        current = models[arm].to(device).eval()
        scorers[arm] = CScoreMLP(current.frontend).eval().requires_grad_(True)
        if sum(parameter.numel() for parameter in scorers[arm].parameters()) != PARAMETERS:
            raise RuntimeError('Expected original20,832 C-score parameters')
        frozen[arm] = snapshot_frozen_state(current)
        if any(name in frozen[arm] for name, parameter in current.named_parameters() if parameter.requires_grad):
            raise RuntimeError('Frozen snapshot includes trainable C scoring weights')
    criterion = cfg.criterion.to(device).eval()
    if (criterion.boxes_weight_format is not None or criterion.alpha != .75 or criterion.gamma != 2.
            or 'vfl' not in criterion.losses or criterion.weight_dict.get('loss_ddf', 0.) != 0.
            or any(criterion.weight_dict.get(name) != weight for name, weight in
                   (('loss_vfl', 1.), ('loss_bbox', 5.), ('loss_giou', 2.)))):
        raise ValueError('Expected VFL alpha.75/gamma2, final weights1/5/2, boxes_weight_format=None and DDFoff')
    metadata.update(method=METHOD, seed=0, data_epoch=DATA_EPOCH, attempted_steps=STEPS,
        arms=dict(control='original full C-pool VFL',
                  task_gradient='same full-pool VFL plus final task gradient through local selection'),
        auxiliary_weights=WEIGHTS, trainable_parameters=PARAMETERS, allowed_parameter_prefixes=PREFIXES,
        new_parameters=0, additional_image_sampling=False, inference_graph_unchanged=True,
        original_detector_frozen_except_c_score_mlp=True, original_batchnorm_frozen=True,
        scorer_wrapper='external DDP sharing original C modules, never registered back on detector',
        scoring_inputs='detached raw boundary384, base logits and original classifier weight',
        bridge='hard tuple values unchanged; shared sigmoid(score_in-score_out)-detach across content/ref/Q evidence',
        pair_rule='GT-free cutoff rank300 and maximum coarse-IoU unselected same-C-class candidate; requireIoU>0',
        pair_ties='original stable C-score ranking', overlap_threshold_scan=False,
        candidate_values_detached=True, original_decoder_and_g5_detaches_preserved=True,
        pool_supervision='each arm current original1200-pool Hungarian and full VFL, including all positive matches',
        task_supervision='dynamic final Hungarian VFL+5L1+2GIoU only; excludes auxiliary/DN losses',
        task_outer_weight=1., no_pair_behavior='zero final-task gradient; original full-pool VFL retained',
        gt_normalization='same all-rank mean GT count clamped to one for pool and final losses',
        gradient_inspection='preflight separate gradients to shadow live logits only; combined parameter gradient after one backward',
        logit_statistics_are_parameter_statistics=False, optimizer='AdamW', lr=LR, weight_decay=0.,
        clip_grad_norm=1., dtype='float32', train_batch_size=16, val_batch_size=32, image_size=[640, 640],
        candidate_pool=1200, num_queries=300, g5_layers=6, ddf_weight=0., new_ema=False,
        initialization_component='ema.module', evaluation_component='model',
        preflight_steps=2, preflight_updates_discarded=True, evaluation_steps=[100, 200],
        inference_evaluation='native model without bridge/shadow hooks',
        no_source_off_recovery='C weights are updated; bridge ON/OFF compares the same current weights only',
        checkpoint_payload='original CMLP plus optimizer and source reference',
        further_confirmation_rule='consistent positive AP/APs at100/200 versus source and control; '
            'approximately+0.15AP/+0.10APs versus source before further confirmation')
    check_trainable(models, scorers)
    return cfg, models, scorers, criterion, frozen, metadata


def fixed_inputs(context):
    return dict({name: context.original_pool[name] for name in
                 ('ids', 'base_logits', 'boxes', 'memory', 'coarse_unact')}, raw_evidence=context.raw_evidence)


def check_fixed_inputs(expected, context):
    actual = fixed_inputs(context)
    for name, value in expected.items():
        if not torch.equal(value, actual[name]):
            raise RuntimeError(f'C-only training changed original scoring input: {name}')


def logit_gradients(pool_loss, task_loss, live_logits):
    first = torch.autograd.grad(pool_loss, live_logits, retain_graph=True)[0].detach()
    second = torch.autograd.grad(task_loss, live_logits, retain_graph=True)[0].detach()
    if not bool(torch.isfinite(first).all() & torch.isfinite(second).all()):
        raise RuntimeError('Nonfinite separate loss gradients at live logits')
    return first, second


def model_forward(model, images, inspect):
    with torch.autocast(device_type='cuda', enabled=False), \
            wide_training_context(model, checkpoint_encoding=False) as execution:
        output = model(images)
        stats = model.boundary_content.last_stats
        if (not model.first_sampling_enabled or not stats['enabled'] or not stats['dn_exact']
                or stats['dn_queries'] != 0 or output['pred_boxes'].shape[1:] != (300, 4)):
            raise RuntimeError('Original Q, 300 ordinary queries and six G5 layers must remain active')
        report = validate_cache_counts(execution.report()) if inspect else None
    return output, report


def same_weight_bridge_check(models, scorers, loader, device, check_pair=False):
    """Use raw scorers here; do not leave a DDP forward awaiting backward."""
    images = next(iter(loader))[0].to(device)
    first, reports = None, {}
    for arm in ARMS:
        with LocalSelectionGradientContext(models[arm], scorers[arm], enabled=False) as context:
            off, off_count = model_forward(models[arm], images, True)
            original = fixed_inputs(context)
            selected = context.original_pool['selected_local']
            context.enabled = True
            on, on_count = model_forward(models[arm], images, True)
            check_fixed_inputs(original, context)
            if (not torch.equal(selected, context.original_pool['selected_local'])
                    or any(not torch.equal(off[key], on[key]) for key in ('pred_logits', 'pred_boxes'))):
                raise RuntimeError('Same-weight bridge ON/OFF must preserve actual predictions and selection')
            if check_pair and first is not None and any(not torch.equal(first[key], on[key])
                                                         for key in ('pred_logits', 'pred_boxes')):
                raise RuntimeError('Initial paired predictions differ')
            first = {key: value.detach() for key, value in on.items() if key in ('pred_logits', 'pred_boxes')}
            reports[arm] = dict(on_off_predictions_exact=True, original_inputs_exact=True,
                shadow_max_abs_error=context.shadow_max_abs_error, execution=dict(off=off_count, on=on_count))
    return dict(arms=reports, same_current_weights=True, pair_predictions_checked=check_pair)


@contextmanager
def suspended(contexts):
    for context in contexts.values():
        context.__exit__(None, None, None)
    try:
        yield
    finally:
        for context in contexts.values():
            context.__enter__()


def train_batch(models, scorers, contexts, criterion, optimizers, images, targets, step, inspect):
    normalizer = images.new_tensor(sum(len(target['labels']) for target in targets))
    torch.distributed.all_reduce(normalizer)
    normalizer = float((normalizer/dist_utils.get_world_size()).clamp_min(1))
    rng = capture_torch_rng()
    rows, first_inputs, first_output = {}, None, None
    for arm in ARMS:
        if arm == ARMS[1]:
            restore_torch_rng(rng)
        optimizers[arm].zero_grad(set_to_none=True)
        output, execution = model_forward(models[arm], images, inspect)
        context = contexts[arm]
        pool, live = context.original_pool, context.live_logits
        if pool['logits'].shape[1:] != (1200, 10) or pool['selected_local'].shape[1:] != (300,):
            raise RuntimeError('Expected original VisDrone C pool1200/query300')
        if any(value.requires_grad for value in context.inputs()):
            raise RuntimeError('Shadow scorer inputs must remain detached')
        if first_inputs is None:
            first_inputs = fixed_inputs(context)
            first_output = {key: value.detach() for key, value in output.items()
                            if key in ('pred_logits', 'pred_boxes')}
        else:
            check_fixed_inputs(first_inputs, context)
            if step == 0 and any(not torch.equal(first_output[key], output[key])
                                 for key in ('pred_logits', 'pred_boxes')):
                raise RuntimeError('Initial paired training predictions differ')
        if context.shadow_max_abs_error > 1e-6:
            raise RuntimeError('Actual C scores differ from shadow recomputation')
        actual = dict(pred_logits=pool['logits'], pred_boxes=pool['boxes'])
        with torch.no_grad():
            indices = criterion.matcher(actual, targets)['indices']
            loss_meta = criterion.get_loss_meta_info('vfl', actual, targets, indices)
        pool_loss = criterion.loss_labels_vfl(dict(actual, pred_logits=live), targets, indices,
            normalizer, **loss_meta)['loss_vfl'] * criterion.weight_dict['loss_vfl']
        final_losses, _ = dynamic_final_loss(output, targets, criterion, normalizer)
        task_loss = final_losses['total'] + context.zero
        loss = pool_loss + WEIGHTS[arm]*task_loss
        if any(not bool(torch.isfinite(value)) for value in (pool_loss, task_loss, loss)):
            raise RuntimeError('Nonfinite pool or final task loss')
        local_pairs = int(context.pairs['batch_indices'].numel())
        global_pairs = images.new_tensor(local_pairs)
        torch.distributed.all_reduce(global_pairs)
        inspection = None
        if inspect:
            pool_grad, task_grad = logit_gradients(pool_loss, task_loss, live)
            if (not context.enabled or not local_pairs) and float(task_grad.abs().max()) != 0.:
                raise RuntimeError('Disabled/no-pair bridge must have exactly zero task gradient')
            values = torch.stack((pool_grad.square().sum(), task_grad.square().sum(), (pool_grad*task_grad).sum()))
            torch.distributed.all_reduce(values)
            first_norm, second_norm = float(values[0].sqrt()), float(values[1].sqrt())
            if context.enabled and int(global_pairs) > 0 and not second_norm > 0:
                raise RuntimeError('Nonempty global local-pair supervision needs a nonzero task gradient')
            inspection = dict(scope='shadow live logits, not C parameter gradients',
                global_pool_gradient_norm=first_norm, global_task_gradient_norm=second_norm,
                global_cosine=float(values[2])/(first_norm*second_norm) if first_norm*second_norm > 0 else None,
                local_pool_gradient_norm=float(pool_grad.norm()), local_task_gradient_norm=float(task_grad.norm()))
        loss.backward()
        if any(parameter.grad is None for parameter in scorers[arm].parameters()):
            raise RuntimeError('All original C scoring parameters must participate in combined backward')
        gradient = torch.cat([parameter.grad.flatten() for parameter in scorers[arm].parameters()])
        if not bool(torch.isfinite(gradient).all()) or not float(gradient.norm()) > 0:
            raise RuntimeError('Combined original C parameter gradient must be finite and nonzero')
        sync_error = None
        if inspect:
            averaged = gradient.clone()
            torch.distributed.all_reduce(averaged)
            averaged.div_(dist_utils.get_world_size())
            sync_error = float((gradient-averaged).abs().max())
            if not torch.allclose(gradient, averaged, atol=1e-7, rtol=1e-5):
                raise RuntimeError('Combined C parameter gradients are not synchronized')
            check_trainable(models, scorers)
        norm = float(torch.nn.utils.clip_grad_norm_(scorers[arm].parameters(), 1.))
        if not math.isfinite(norm):
            raise RuntimeError('Nonfinite combined gradient norm')
        global_losses = torch.stack((pool_loss.detach(), task_loss.detach(), loss.detach()))
        torch.distributed.all_reduce(global_losses)
        global_losses.div_(dist_utils.get_world_size())
        rows[arm] = dict(pool_vfl=float(pool_loss.detach()), final_task_loss=float(task_loss.detach()),
            loss=float(loss.detach()), weighted_task_loss=WEIGHTS[arm]*float(task_loss.detach()),
            final_components={key: float(final_losses[key].detach()) for key in ('loss_vfl', 'loss_bbox', 'loss_giou')},
            global_mean_pool_vfl=float(global_losses[0]), global_mean_final_task=float(global_losses[1]),
            global_mean_total_loss=float(global_losses[2]), gt_normalizer=normalizer,
            local_eligible_pairs=local_pairs, global_eligible_pairs=int(global_pairs),
            global_active_pairs=int(global_pairs) if context.enabled else 0,
            logit_gradient_inspection=inspection, combined_parameter_gradient_norm=float(gradient.norm()),
            preclip_norm=norm, gradient_sync_max_abs=sync_error,
            shadow_max_abs_error=context.shadow_max_abs_error,
            original_scoring_inputs_exact=True, execution=execution)
        after = capture_torch_rng()
        if arm == ARMS[0]:
            first_after = after
        elif not same_torch_rng(first_after, after):
            raise RuntimeError('Paired forwards consumed different Torch RNG trajectories')
    if step == 0 and rows[ARMS[0]]['pool_vfl'] != rows[ARMS[1]]['pool_vfl']:
        raise RuntimeError('Initial paired full-pool VFL must match exactly')
    for optimizer in optimizers.values():
        optimizer.step()
    return rows


def save_evaluation(cfg, models, scorers, criterion, optimizers, loader, device, output, step, metadata):
    results = {arm: evaluate_model(cfg, model, criterion, loader, device, DATA_EPOCH)
               for arm, model in models.items()}
    comparison = dict(step=step, cases=results,
        task_gradient_minus_control_points=[100*(a-b) for a, b in
            zip(results[ARMS[1]]['metrics12'], results[ARMS[0]]['metrics12'])],
        delta_initial_points={arm: [100*(a-b) for a, b in
            zip(results[arm]['metrics12'], metadata['expected_metrics'])] for arm in ARMS})
    if dist_utils.is_main_process():
        write_json(output/f'comparison_step_{step:03d}.json', comparison)
        for arm in ARMS:
            torch.save(dict(c_score_mlp={key: value.detach().cpu() for key, value in scorers[arm].state_dict().items()},
                optimizer=optimizers[arm].state_dict(), arm=arm, step=step, method=METHOD,
                source_checkpoint=metadata['checkpoint'], source_component='ema.module',
                initialization=metadata, metrics=results[arm]), output/f'{arm}_step_{step:03d}.pth')
        print(json.dumps(dict(step=step, task_gradient_minus_control_points=
                              comparison['task_gradient_minus_control_points'])), flush=True)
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
                    or metadata['trainable_parameters'] != PARAMETERS or metadata['lr'] != LR
                    or metadata['auxiliary_weights'] != WEIGHTS or metadata['attempted_steps'] != STEPS
                    or prior['successful_updates'] != 2 or (output/'training_started.json').exists()):
                raise ValueError('Training requires this experiment\'s passed two-step preflight and a fresh output')
    torch.distributed.barrier()
    cfg, models, scorers, criterion, frozen, metadata = build_pair(args, device)
    val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    val_loader.generator = torch.Generator().manual_seed(100000+rank)
    if args.phase == 'preflight':
        initial = {arm: evaluate_model(cfg, models[arm], criterion, val_loader, device, DATA_EPOCH) for arm in ARMS}
        if any(case['metrics12'] != metadata['expected_metrics'] for case in initial.values()):
            raise RuntimeError('Both original initial weights must exactly reproduce all twelve metrics')
        onoff = same_weight_bridge_check(models, scorers, val_loader, device, check_pair=True)
        if rank == 0:
            write_json(output/'initial_evaluation.json', dict(cases=initial, source_metrics_exact=True, **onoff))
            write_json(output/'settings.json', metadata)
            write_json(output/'source.json', dict(source=str(ROOT), entry=str(Path(__file__).resolve()),
                module=str(ROOT/'tools/c_local_selection_gradient.py'), config=metadata['config'],
                checkpoint=metadata['checkpoint'], reference=str(args.reference.resolve())))
    parallel = {arm: torch.nn.parallel.DistributedDataParallel(scorers[arm], device_ids=[device.index],
                broadcast_buffers=False) for arm in ARMS}
    contexts = {arm: LocalSelectionGradientContext(models[arm], parallel[arm], enabled=arm == ARMS[1]) for arm in ARMS}
    optimizers = {arm: torch.optim.AdamW(scorers[arm].parameters(), lr=LR, weight_decay=0., betas=(.9, .999))
                  for arm in ARMS}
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
    start = time.monotonic()
    if rank == 0 and args.phase == 'train':
        write_json(output/'training_started.json', metadata)
    with ExitStack() as stack:
        for context in contexts.values():
            stack.enter_context(context)
        for step in range(attempts):
            images, targets = next(iterator)
            if tuple(images.shape[-2:]) != (640, 640):
                raise RuntimeError('Expected fixed640 late-stage training inputs')
            traces.append([int(target['image_id']) for target in targets])
            images = images.to(device)
            targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                        for key, value in target.items()} for target in targets]
            rows = train_batch(models, scorers, contexts, criterion, optimizers,
                               images, targets, step, inspect=args.phase == 'preflight')
            row = dict(step=step+1, successful_updates=step+1, skipped_updates=0,
                       arms=rows, paired_torch_rng_exact=True, elapsed_seconds=time.monotonic()-start)
            if args.phase == 'preflight':
                checks.append(row)
            if rank == 0:
                with (output/f'{args.phase}_metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                if step == 0 or (step+1) % 20 == 0:
                    print(json.dumps(dict(phase=args.phase, step=step+1,
                        losses={arm: rows[arm]['loss'] for arm in ARMS},
                        local_domain_global_pairs=rows[ARMS[1]]['global_eligible_pairs'])), flush=True)
            del images, targets
            if args.phase == 'train' and step+1 in (100, 200):
                with suspended(contexts):
                    evaluations[str(step+1)] = save_evaluation(cfg, models, scorers, criterion,
                        optimizers, val_loader, device, output, step+1, metadata)
    for arm in ARMS:
        check_frozen_state(models[arm], frozen[arm])
    check_trainable(models, scorers)
    same_weight = same_weight_bridge_check(models, scorers, val_loader, device)
    for arm in ARMS:
        check_frozen_state(models[arm], frozen[arm])
    gathered = dist_utils.all_gather(dict(rank=rank, successful_updates=attempts, skipped_updates=0,
        non_c_parameters_and_all_buffers_exact=True, records=checks, input_trace=traces,
        same_weight_bridge_predictions=same_weight))
    if rank == 0:
        summary = dict(passed=True, phase=args.phase, initialization=metadata, ranks=gathered,
            successful_updates=attempts, skipped_updates=0, frozen_non_c_state_exact=True,
            same_weight_bridge_predictions_exact=True, preflight_updates_discarded=args.phase == 'preflight',
            elapsed_seconds=time.monotonic()-start)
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
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == '__main__':
    main()
