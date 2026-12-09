#!/usr/bin/env python3
"""Evaluate the two prespecified decoder/G5 swaps of seed-0 wide adaptation checkpoints."""
import argparse
from collections import defaultdict
from copy import copy
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import evaluate_shared_g5_archive as archive
from tools import profile_shared_g5_inference as stage1
from tools.evaluate_g5_wide_adaptation import paired_model_spec, run_evaluation
from tools.train_g5_cache_adaptation_pair import DECODER_PREFIXES

G5_PREFIX = 'refiner.heads.'
COMBINATIONS = (('D1_G5_2', 1, 2), ('D2_G5_1', 2, 1))
SAVE_MARGIN_POINTS = .05
METHOD = 'g5_wide_component_swap'


def assert_no_crossing_aliases(state):
    storage_keys = defaultdict(list)
    for name, tensor in state.items():
        if tensor.numel():
            storage_keys[(tensor.device, tensor.untyped_storage().data_ptr())].append(name)
    alias_groups = [group for group in storage_keys.values() if len(group) > 1]
    for names in alias_groups:
        parts = {name.startswith(G5_PREFIX) for name in names}
        if len(parts) > 1:
            raise ValueError(f'Cross-component storage alias would overwrite a donor tensor: {names}')
    return alias_groups


def validate_state_pair(first, second, trainable):
    if first.keys() != second.keys():
        raise ValueError('Both raw model checkpoints must use identical tensor keys')
    for state in (first, second):
        assert_no_crossing_aliases(state)
    changes = dict(decoder=0, g5=0)
    for name, before in first.items():
        after = second[name]
        if before.shape != after.shape or before.dtype != after.dtype:
            raise ValueError(f'State tensor shape or dtype changed: {name}')
        if torch.equal(before, after):
            continue
        if name.startswith(G5_PREFIX):
            layer, component, *_ = name[len(G5_PREFIX):].split('.')
            unused_encoder = int(layer) > 0 and component in ('projection', 'strip_encoder', 'edge_fusion')
            if name not in trainable or unused_encoder:
                raise ValueError(f'G5 frozen tensor differs across rounds: {name}')
            changes['g5'] += 1
        elif name not in trainable or not name.startswith(DECODER_PREFIXES):
            raise ValueError(f'Non-G5 frozen tensor differs across rounds: {name}')
        else:
            changes['decoder'] += 1
    return changes


def combine_states(decoder_state, g5_state):
    merged = copy(decoder_state)
    for name in merged:
        if name.startswith(G5_PREFIX):
            merged[name] = g5_state[name]
    return merged


def inspect_inputs(base, paths, checkpoints):
    for period, checkpoint in checkpoints.items():
        if (checkpoint.get('arm') != 'wide' or checkpoint.get('seed') != 0
                or checkpoint.get('completed_epochs') != period or not checkpoint.get('frozen_state_exact')
                or checkpoint.get('attempted_updates') != 404):
            raise ValueError(f'Expected seed-0 wide adaptation checkpoint from completed epoch {period}')
        archive.compare_metrics(checkpoint['metrics'], checkpoint['metrics'])
    specs = {period: paired_model_spec(base, paths[period], checkpoint)
             for period, checkpoint in checkpoints.items()}
    first, second = checkpoints[1], checkpoints[2]
    for name in ('initialization', 'training_scope', 'learning_rates'):
        if first[name] != second[name]:
            raise ValueError(f'Original wide adaptation protocols differ in {name}')
    trainable = set(first['training_scope']['trainable_names'])
    frozen = set(first['training_scope']['frozen_names'])
    if trainable.intersection(frozen):
        raise ValueError('Checkpoint marks one or more tensors both trainable and frozen')
    changes = validate_state_pair(first['model'], second['model'], trainable)
    return specs, changes


def save_best_hybrid(output, cases, paths, checkpoints, threshold):
    name, winner = max(cases.items(), key=lambda item: item[1]['metric_points']['AP'])
    if winner['metric_points']['AP'] < threshold:
        return None

    decoder_epoch, g5_epoch = winner['decoder_epoch'], winner['g5_epoch']
    checkpoint = output/f'{name}.pth'
    torch.save(dict(model=combine_states(checkpoints[decoder_epoch]['model'], checkpoints[g5_epoch]['model']),
        training_method=METHOD, evaluation_component='model', initialization_component='ema',
        shared_initialization_checkpoint=checkpoints[1]['source_checkpoint'], new_ema=False,
        cache_mode='shared_evidence', evidence_mode='wide_band', wide_band_step_px=2., wide_chunk_size=128,
        source_checkpoints=dict(decoder=str(paths[decoder_epoch]), g5=str(paths[g5_epoch])),
        source_completed_epochs=dict(decoder=decoder_epoch, g5=g5_epoch),
        metrics=[winner['metrics'][name] for name in archive.METRIC_NAMES],
        inference_only_weight_swap=True, ap_save_threshold_points=threshold), checkpoint)
    return str(checkpoint)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--epoch-1', type=Path, required=True)
    parser.add_argument('--epoch-2', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if (output/'summary.json').exists() or any((output/f'{name}.pth').exists() for name, _, _ in COMBINATIONS):
        raise ValueError('Refusing to replace an existing component-swap result')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('Evaluate the component swaps in one GPU process')
    base = archive.read_spec(args.model_spec)
    if Path(base['source']) != ROOT:
        raise ValueError('Execute the component-swap runner from the selected frozen source')
    paths = {1: args.epoch_1.resolve(), 2: args.epoch_2.resolve()}
    checkpoints = {period: torch.load(path, map_location='cpu', weights_only=False)
                   for period, path in paths.items()}
    specs, changes = inspect_inputs(base, paths, checkpoints)
    paired_initial = checkpoints[1]['initialization']['reference_metrics_by_arm']
    for reference in paired_initial.values():
        archive.compare_metrics(reference, reference)
    original_ap = {period: 100 * checkpoint['metrics'][0] for period, checkpoint in checkpoints.items()}
    entry = stage1.benchmark_entry()
    model, postprocessor, _ = stage1.prepare(entry, specs[1])
    model.float().requires_grad_(False)
    model_aliases = assert_no_crossing_aliases(model.state_dict())
    model.load_state_dict(checkpoints[2]['model'], strict=True)

    cases = {}
    for name, decoder_epoch, g5_epoch in COMBINATIONS:
        merged = combine_states(checkpoints[decoder_epoch]['model'], checkpoints[g5_epoch]['model'])
        model.load_state_dict(merged, strict=True)
        if any(not torch.equal(value.detach().cpu(), merged[key]) for key, value in model.state_dict().items()):
            raise RuntimeError(f'Strict load of {name} did not preserve every donor tensor')
        result = run_evaluation(entry, model, postprocessor, specs[decoder_epoch], 'wide', paired_initial)
        if not result['passed']:
            raise RuntimeError(f'Component-swap evaluation did not preserve {name} weights or methods')
        ap = result['metric_points']['AP']
        result.update(decoder_epoch=decoder_epoch, g5_epoch=g5_epoch,
                      ap_minus_epoch_1_points=ap - original_ap[1], ap_minus_epoch_2_points=ap - original_ap[2])
        cases[name] = result
        print(json.dumps(dict(case=name, ap_points=ap, ap_minus_epoch_1_points=result['ap_minus_epoch_1_points'],
                              ap_minus_epoch_2_points=result['ap_minus_epoch_2_points'])), flush=True)

    output.mkdir(parents=True, exist_ok=True)
    threshold = original_ap[1] + SAVE_MARGIN_POINTS
    saved = save_best_hybrid(output, cases, paths, checkpoints, threshold)
    d1_g2, d2_g1 = (cases[name]['metric_points']['AP'] for name, _, _ in COMBINATIONS)
    changes_at_fixed_donor = dict(
        decoder_with_g5_epoch_1=d2_g1 - original_ap[1], decoder_with_g5_epoch_2=original_ap[2] - d1_g2,
        g5_with_decoder_epoch_1=d1_g2 - original_ap[1], g5_with_decoder_epoch_2=original_ap[2] - d2_g1)
    archive.write_json(output/'summary.json', dict(passed=True, training_method=METHOD,
        inference_only_weight_swap=True, source_paths={str(key): str(path) for key, path in paths.items()},
        original_ap_points=original_ap, changed_tensors=changes, frozen_state_exact=True,
        model_storage_aliases=model_aliases, cross_component_aliases=False,
        ap_change_at_fixed_donor_points=changes_at_fixed_donor, cases=cases,
        ap_save_margin_points=SAVE_MARGIN_POINTS, ap_save_threshold_points=threshold,
        saved_checkpoint=saved, environment=stage1.environment()))


if __name__ == '__main__':
    main()
