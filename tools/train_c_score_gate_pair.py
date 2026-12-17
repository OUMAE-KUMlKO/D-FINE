#!/usr/bin/env python3
"""Reuse the validated 200-step pair for a scoring-only C query gate."""
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import train_c_native_anchor_pair as pair
from tools.c_score_query_gate import install_score_query_gate, CScoreQueryGateContext

_build_pair = pair.build_pair
_train_batch = pair.train_batch
_save_pair_evaluation = pair.save_pair_evaluation
GATES = {}


def gate_stats(context):
    return {key: float(value) if isinstance(value, torch.Tensor) else value
            for key, value in context.last_stats.items()}


def build_pair(args, device):
    cfg, models, criteria, frozen, optimizers, metadata = _build_pair(args, device)
    for arm, model in models.items():
        if model.frontend.query_gate is not None:
            raise ValueError('The upstream evidence gate must remain disabled')
        head = install_score_query_gate(model).to(device)
        if sum(parameter.numel() for parameter in head.parameters()) != 8224:
            raise ValueError('Expected a 256-to-32 gate with affine-free normalization')
        head.requires_grad_(arm == 'anchored')
        if arm == 'anchored':
            optimizers[arm].add_param_group(dict(params=list(head.parameters()), lr=1e-4,
                weight_decay=cfg.yaml_cfg['optimizer']['weight_decay']))
        frozen[arm] = pair.snapshot_frozen_state(model)
        assigned = [id(parameter) for group in optimizers[arm].param_groups for parameter in group['params']]
        if len(assigned) != len(set(assigned)) or set(assigned) != {
                id(parameter) for parameter in model.parameters() if parameter.requires_grad}:
            raise RuntimeError('Each active parameter must enter the optimizer exactly once')
        context = CScoreQueryGateContext(model, enabled=arm == 'anchored')
        GATES[arm] = context
        context.__enter__()
    first, second = (models[arm].state_dict() for arm in pair.ARMS)
    if first.keys() != second.keys() or any(not torch.equal(value, second[key]) for key, value in first.items()):
        raise RuntimeError('Paired initial states including the new gate must be identical')
    metadata.update(method='C scoring-only candidate-conditioned gate',
        arm_meanings=dict(control='original C, gate bypassed and frozen',
                          anchored='C scoring gate enabled; no score anchoring loss'),
        native_score_anchor_weight=0., gate_parameters=8224, gate_lr=1e-4,
        gate_condition_detached=True, gate_initial_value=1., gate_location='fusion output',
        q_evidence_processing_unchanged=True, additional_image_sampling=False,
        trained_state_tensors=len(first),
        trainable_parameters_by_arm={arm: sum(p.numel() for p in model.parameters() if p.requires_grad)
                                     for arm, model in models.items()})
    return cfg, models, criteria, frozen, optimizers, metadata


def train_batch(models, parallel, criteria, optimizers, scalers, routes, anchors,
                images, targets, step, inspect=False):
    rows, stepped = _train_batch(models, parallel, criteria, optimizers, scalers, routes,
                                anchors, images, targets, step, inspect=inspect)
    for arm in pair.ARMS:
        rows[arm]['score_gate'] = gate_stats(GATES[arm])
    if inspect:
        norm = pair.gradient_norm(models['anchored'], 'frontend.score_query_gate.')
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError('The new scoring gate must receive a finite nonzero gradient')
        parameters = list(models['anchored'].frontend.score_query_gate.parameters())
        if not any(bool(parameter.detach().ne(0).any()) for parameter in parameters):
            raise RuntimeError('The scoring gate did not update')
        rows['anchored']['score_gate'].update(gradient_norm=norm, parameters_updated=True)
    if step == 0:
        if rows['control']['anchor']['corrected_vfl'] != rows['anchored']['anchor']['corrected_vfl']:
            raise RuntimeError('Initial encoder VFL must also remain exactly unchanged')
        rows['initial_comparison'].update(only_changed_loss=None,
                                         all_original_losses_exact=True)
    return rows, stepped


def save_pair_evaluation(cfg, models, criteria, loader, device, output, step, metadata):
    _save_pair_evaluation(cfg, models, criteria, loader, device, output, step, metadata)
    if step != 200:
        return
    context = GATES['anchored']
    context.enabled = False
    try:
        off = pair.evaluate_model(cfg, models['anchored'], criteria['anchored'],
                                  loader, device, pair.DATA_EPOCH)
    finally:
        context.enabled = True
    off.update(scoring_intervention=True, intervention='disable only C scoring gate')
    if pair.dist_utils.is_main_process():
        import json
        comparison = json.loads((output/'comparison_step_200.json').read_text())
        on = comparison['cases']['anchored']
        pair.write_json(output/'gate_onoff_step_200.json', dict(on=on, off=off,
            on_minus_off_points=[100*(a-b) for a,b in zip(on['metrics12'], off['metrics12'])],
            same_trained_weights=True, off_retains_all_training_adaptation=True))
    torch.distributed.barrier()


def main():
    pair.WEIGHTS = dict(control=0., anchored=0.)
    pair.build_pair = build_pair
    pair.train_batch = train_batch
    pair.save_pair_evaluation = save_pair_evaluation
    try:
        pair.main()
    finally:
        for context in reversed(list(GATES.values())):
            context.__exit__(None, None, None)
        GATES.clear()


if __name__ == '__main__':
    main()
