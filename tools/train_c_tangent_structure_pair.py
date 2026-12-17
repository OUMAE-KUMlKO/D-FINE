#!/usr/bin/env python3
"""Frozen C-pool VFL pair: pooled versus preserved native tangent samples."""
import copy
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import train_c_fine_boundary_pair as base
from tools.c_tangent_structure import TangentStructureResidual, TangentStructureContext

ARMS = ('pooled', 'structured')
METHOD = 'frozen_c_pool_vfl_pooled_vs_native_tangent_structure'
HEAD_PARAMETERS, STEPS, DATA_EPOCH = 36896, 200, 85
_write_json = base.write_json


def write_json(path, value):
    if path.name == 'source.json':
        value = dict(value, entry=str(Path(__file__).resolve()),
                     module=str(ROOT/'tools/c_tangent_structure.py'),
                     shared_runner=str(ROOT/'tools/train_c_fine_boundary_pair.py'))
    _write_json(path, value)


def build_pair(args, device):
    cfg, model, metadata = base.build_model(args)
    if metadata['epoch'] != DATA_EPOCH or round(100*metadata['expected_metrics'][0], 6) != 30.354534:
        raise ValueError('Expected the original epoch86 EMA with AP30.354534')
    front = model.frontend
    if (getattr(front, 'rank_by_native_class', False) or front.selection_penalty != 0
            or any(getattr(front, name, None) is not None for name in
                   ('quality_rank_head', 'fine_evidence_head', 'tangent_structure_head', 'query_gate'))):
        raise ValueError('Other C scoring interventions must be absent')
    models = dict(pooled=model, structured=copy.deepcopy(model))
    frozen = {arm: base.snapshot_frozen_state(current) for arm, current in models.items()}
    if any(not torch.equal(value, models['structured'].state_dict()[name])
           for name, value in models['pooled'].state_dict().items()):
        raise RuntimeError('Original paired detector states differ')
    torch.manual_seed(0)
    heads = dict(pooled=TangentStructureResidual(pooled=True), structured=TangentStructureResidual(pooled=False))
    heads['structured'].load_state_dict(heads['pooled'].state_dict(), strict=True)
    contexts = {}
    for arm in ARMS:
        models[arm].to(device).eval()
        heads[arm].to(device).float().eval()
        if sum(parameter.numel() for parameter in heads[arm].parameters()) != HEAD_PARAMETERS:
            raise RuntimeError('Each tangent head must have exactly 36,896 parameters')
        contexts[arm] = TangentStructureContext(models[arm], heads[arm])
    criterion = cfg.criterion.to(device).eval()
    if ('vfl' not in criterion.losses or criterion.weight_dict.get('loss_ddf', 0.) != 0.
            or criterion.weight_dict['loss_vfl'] <= 0):
        raise ValueError('Original encoder VFL and disabled DDF are required')
    metadata.update(method=METHOD, seed=0, attempted_steps=STEPS, data_epoch=DATA_EPOCH,
        arms=dict(pooled='native valid-weighted tangent mean repeated across three tangent positions',
                  structured='native valid-masked three tangent positions retained separately'),
        head_parameters=HEAD_PARAMETERS, initial_head_states_exact=True,
        readout='zero-initialized Linear1152->32; no new projection',
        value_slots_before_repeat=dict(pooled=384, structured=1152),
        equal_parameter_count_does_not_imply_equal_expressive_capacity=True,
        additional_image_sampling=False, evidence_source='the same original C 3x3 boundary samples',
        original_detector_frozen=True, original_batchnorm_frozen=True,
        initialization_component='ema.module', evaluation_component='model', new_ema=False,
        detector_mode='FP32 eval/no_grad; only the tangent-structure readout is trained',
        supervision='original C pool1200 Hungarian and VFL; no final300 quality targets',
        num_gt_normalization='all-rank mean GT count clamped to at least one',
        vfl_alpha=criterion.alpha, vfl_gamma=criterion.gamma,
        vfl_weight=criterion.weight_dict['loss_vfl'], boxes_weight_format=criterion.boxes_weight_format,
        optimizer='AdamW', lr=1e-3, weight_decay=0., clip_grad_norm=1., dtype='float32',
        train_batch_size=16, val_batch_size=32, image_size=[640, 640],
        num_queries=300, candidate_pool=1200, g5_layers=6, ddf_weight=0.,
        original_q_g5_interfaces_and_detach_preserved=True, preflight_updates_discarded=True,
        checkpoint_payload='head/optimizer plus original checkpoint reference',
        further_confirmation_rule='positive AP/APs at both100/200; final gain versus original approximately '
                                 '+0.15 AP/+0.10 APs; outperforming pooled alone is insufficient')
    return cfg, models, heads, contexts, criterion, frozen, metadata


def check_trainable_parameters(models, heads):
    for arm in ARMS:
        active = {id(parameter) for parameter in models[arm].parameters() if parameter.requires_grad}
        if (active != {id(parameter) for parameter in heads[arm].parameters()}
                or models[arm].frontend.tangent_structure_head is not heads[arm]):
            raise RuntimeError('Only the registered tangent readout may be trainable')
        if any(module.training for module in models[arm].modules()
               if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)):
            raise RuntimeError('Original BatchNorm must remain in evaluation mode')
    if any(first is second for first, second in zip(heads['pooled'].parameters(), heads['structured'].parameters())):
        raise RuntimeError('The paired heads must not share parameters')


def check_sampling(context):
    if context.structured_calls != 1:
        raise RuntimeError('The original C evidence sampling function must execute exactly once per forward')


def initial_prediction_check(models, contexts, loader, device):
    images = next(iter(loader))[0].to(device)
    original, reports = None, {}
    for arm in ARMS:
        contexts[arm].enabled = False
        disabled, _ = base.detector_forward(models[arm], images, inspect=True)
        check_sampling(contexts[arm])
        contexts[arm].enabled = True
        enabled, report = base.detector_forward(models[arm], images, inspect=True)
        check_sampling(contexts[arm])
        if not all(torch.equal(disabled[key], enabled[key]) for key in ('pred_logits', 'pred_boxes')):
            raise RuntimeError(f'{arm}: zero-initialized head changed predictions')
        if original is not None and not all(torch.equal(original[key], enabled[key])
                                            for key in ('pred_logits', 'pred_boxes')):
            raise RuntimeError('Initially identical heads must give identical paired predictions')
        original = {key: enabled[key].detach().clone() for key in ('pred_logits', 'pred_boxes')}
        reports[arm] = dict(on_off_predictions_exact=True, original_c_sampling_calls_off=1,
                           original_c_sampling_calls_on=1, execution=report)
    return dict(pair_predictions_exact=True, arms=reports)


def train_batch(models, heads, contexts, parallel, criterion, optimizers, images, targets, step, inspect):
    normalizer = images.new_tensor(sum(len(target['labels']) for target in targets))
    torch.distributed.all_reduce(normalizer)
    normalizer = float((normalizer/base.dist_utils.get_world_size()).clamp(min=1))
    rng = base.capture_torch_rng()
    rows, first_pool, first_inputs = {}, None, None
    for arm in ARMS:
        if arm == 'structured':
            base.restore_torch_rng(rng)
        optimizer, head, context = optimizers[arm], heads[arm], contexts[arm]
        optimizer.zero_grad(set_to_none=True)
        output, execution = base.detector_forward(models[arm], images, inspect)
        check_sampling(context)
        pool = context.pool
        if pool['logits'].shape[:2] != (images.shape[0], 1200) or pool['boxes'].shape[1:] != (1200, 4):
            raise RuntimeError('Use the original 1200-candidate C pool for supervision')
        if first_pool is None:
            first_pool = {key: pool[key].detach() for key in ('ids', 'base_logits', 'boxes')}
        elif any(not torch.equal(first_pool[key], pool[key]) for key in first_pool):
            raise RuntimeError('The two heads changed original C pool identities/logits/boxes')
        actual = dict(pred_logits=pool['logits'].detach(), pred_boxes=pool['boxes'].detach())
        with torch.no_grad():
            indices = criterion.matcher(actual, targets)['indices']
            loss_meta = criterion.get_loss_meta_info('vfl', actual, targets, indices)
        inputs = context.inputs()
        if any(value.requires_grad for value in inputs):
            raise RuntimeError('The original C samples and valid mask must be detached')
        if inspect:
            if first_inputs is None:
                first_inputs = inputs
            elif any(not torch.equal(first, second) for first, second in zip(first_inputs, inputs)):
                raise RuntimeError('Pooled and structured heads must receive the same native samples and validity')
        residual = parallel[arm](*inputs)
        logits = context.classify(residual)
        error = float((logits.detach()-actual['pred_logits']).abs().max())
        if not torch.allclose(logits.detach(), actual['pred_logits'], rtol=1e-6, atol=1e-6):
            raise RuntimeError('Recomputed C scores differ from the actual query-selection scores')
        unweighted = criterion.loss_labels_vfl(dict(actual, pred_logits=logits), targets,
                                              indices, normalizer, **loss_meta)['loss_vfl']
        loss = unweighted * criterion.weight_dict['loss_vfl']
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('Nonfinite original C-pool VFL')
        loss.backward()
        if any(parameter.grad is None for parameter in head.parameters()):
            raise RuntimeError('Every readout parameter must participate in the graph')
        gradients = torch.cat([parameter.grad.flatten() for parameter in head.parameters()])
        if not bool(torch.isfinite(gradients).all()) or not float(gradients.norm()) > 0:
            raise RuntimeError('Tangent readout needs finite nonzero gradients')
        sync_error = None
        if inspect:
            average = gradients.clone()
            torch.distributed.all_reduce(average)
            average.div_(base.dist_utils.get_world_size())
            sync_error = float((gradients-average).abs().max())
            if not torch.allclose(gradients, average, rtol=1e-5, atol=1e-7):
                raise RuntimeError('Readout gradients differ across DDP ranks')
        if any(parameter.grad is not None for parameter in models[arm].parameters() if not parameter.requires_grad):
            raise RuntimeError('A frozen original detector parameter acquired a gradient')
        norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.))
        if not math.isfinite(norm):
            raise RuntimeError('Nonfinite FP32 readout gradient norm')
        optimizer.step()
        rows[arm] = dict(loss=float(loss.detach()), unweighted_vfl=float(unweighted.detach()),
            gt_normalizer=normalizer, matched_candidates=sum(len(src) for src, _ in indices),
            preclip_norm=norm, readout_gradient_norm=float(gradients.norm()),
            selection_logit_max_abs_error=error, residual_abs_mean=float(residual.detach().abs().mean()),
            gradient_sync_max_abs=sync_error, original_c_sampling_calls=context.structured_calls,
            execution=execution)
        after = base.capture_torch_rng()
        if arm == 'pooled':
            pooled_after = after
        elif not base.same_torch_rng(pooled_after, after):
            raise RuntimeError('Paired execution consumed different RNG trajectories')
        del output, logits, residual, loss, unweighted
    return rows


def save_evaluation(cfg, models, heads, contexts, criterion, optimizers, loader, device, output, step, metadata):
    results = {arm: base.evaluate_arm(cfg, models[arm], criterion, loader, device, contexts[arm], arm)
               for arm in ARMS}
    comparison = dict(step=step, cases=results,
        structured_minus_pooled_points=[100*(a-b) for a, b in zip(
            results['structured']['metrics12'], results['pooled']['metrics12'])],
        delta_initial_points={arm: [100*(a-b) for a, b in zip(results[arm]['metrics12'], metadata['expected_metrics'])]
                              for arm in ARMS})
    if base.dist_utils.is_main_process():
        write_json(output/f'comparison_step_{step:03d}.json', comparison)
        for arm in ARMS:
            torch.save(dict(head={key: value.detach().cpu() for key, value in heads[arm].state_dict().items()},
                optimizer=optimizers[arm].state_dict(), arm=arm, pooled=arm == 'pooled', step=step,
                source_checkpoint=metadata['checkpoint'], source_component='ema.module',
                initialization=metadata, metrics=results[arm], original_detector_frozen=True),
                output/f'{arm}_step_{step:03d}.pth')
        print(json.dumps(dict(step=step, structured_minus_pooled_points=comparison['structured_minus_pooled_points'],
                              delta_initial_points=comparison['delta_initial_points'])), flush=True)
    torch.distributed.barrier()
    return comparison


def main():
    # Reuse the established loader/preflight/DDP/evaluation loop without editing it.
    replacements = dict(ARMS=ARMS, METHOD=METHOD, HEAD_PARAMETERS=HEAD_PARAMETERS,
        STEPS=STEPS, DATA_EPOCH=DATA_EPOCH, build_pair=build_pair,
        check_trainable_parameters=check_trainable_parameters,
        initial_prediction_check=initial_prediction_check, train_batch=train_batch,
        save_evaluation=save_evaluation, write_json=write_json, __doc__=__doc__)
    original = {name: getattr(base, name) for name in replacements}
    for name, value in replacements.items():
        setattr(base, name, value)
    try:
        base.main()
    finally:
        for name, value in original.items():
            setattr(base, name, value)


if __name__ == '__main__':
    main()
