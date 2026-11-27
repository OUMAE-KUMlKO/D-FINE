#!/usr/bin/env python3
"""Assess the fixed 24-epoch attention/C pair without discarding failed-pair observations."""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_query_content_ablation import metric_vector
from tools.prepare_g5_freeze_pair import delta, metrics_equal, subtract_delta

GROUPS = ('attention', 'C')
EPOCHS = 24
UPDATES_PER_EPOCH = 404
UPDATES = EPOCHS * UPDATES_PER_EPOCH


def _mismatches(actual, expected):
    if not isinstance(actual, dict):
        return list(expected)
    return [key for key, value in expected.items() if actual.get(key) != value]


def _metrics(value, label, reasons):
    try:
        metric_vector(value)
        json.dumps(value, allow_nan=False)
    except (AttributeError, TypeError, ValueError):
        reasons.append(f'{label}: missing or invalid twelve metrics')
        return None
    return value


def _head_mode(group):
    return dict(content_attention=group == 'attention', content_spatial_mode='none',
                content_spatial_residual=False)


def _valid_inputs(row):
    ids, shape = row.get('image_ids'), row.get('input_hw')
    return (isinstance(ids, list) and len(ids) == 2
            and all(type(value) is int for value in ids)
            and isinstance(shape, list) and len(shape) == 2
            and all(type(value) is int and value > 0 for value in shape))


def compare_runs(manifest, initials, statuses, records, traces, capacities):
    """Return protocol verdict plus valid observations; epochs in reports are one-based."""
    reasons = []
    expected_manifest = dict(groups_in_order=list(GROUPS), seed=0, epochs=EPOCHS,
        primary_epoch=EPOCHS, updates_per_epoch=UPDATES_PER_EPOCH,
        expected_updates_per_group=UPDATES, shared_initial_tensors_equal=True,
        amp_init_scale=256, amp_growth_interval=UPDATES + 1)
    bad = _mismatches(manifest, expected_manifest)
    if bad:
        reasons.append(f'Invalid shared initial state or fixed protocol: {bad}')
    expected_initials = manifest.get('expected_initial_metrics', {})
    if not isinstance(expected_initials, dict):
        expected_initials = {}
    observed_initials, observed_final, observed_epochs = {}, {}, {}
    for group in GROUPS:
        observed_initials[group] = _metrics(initials.get(group), f'{group}: initial', reasons)
        expected_initial = _metrics(expected_initials.get(group), f'{group}: expected initial', reasons)
        if (observed_initials[group] is not None and expected_initial is not None
                and not metrics_equal(observed_initials[group], expected_initial)):
            reasons.append(f'{group}: initial twelve metrics differ from its own initialization')

        status = statuses.get(group, {})
        expected_status = dict(status='completed', mode='g5_pair', g5_update='trainable',
            content_supervision='all', completed_epochs=EPOCHS, total_batch_size=16,
            optimizer_updates=UPDATES, attempted_updates=UPDATES, ema_updates=UPDATES,
            skipped_updates=0, amp_init_scale=256, amp_growth_interval=UPDATES + 1,
            bn_policy='eval_both', gradient_scope='native_all_parameters',
            fixed_state_unchanged=True, g5_state_unchanged=False, multi_seed_repeat=True,
            training_seed=0, planned_epochs=EPOCHS, **_head_mode(group))
        bad = _mismatches(status, expected_status)
        if status.get('score_only_control', False) != (group == 'C'):
            bad.append('score_only_control')
        if bad:
            reasons.append(f'{group}: protocol/state mismatch {bad}')
        observed_final[group] = _metrics(status.get('metrics'), f'{group}: final status', reasons)

        rows = records.get(group, [])
        if [row.get('epoch') for row in rows] != list(range(EPOCHS)):
            reasons.append(f'{group}: missing or unordered fixed epochs')
        observed_epochs[group] = {}
        for row in rows:
            epoch = row.get('epoch')
            if type(epoch) is not int or not 0 <= epoch < EPOCHS:
                reasons.append(f'{group}: invalid epoch index {epoch}')
                continue
            metrics = _metrics(row.get('metrics'), f'{group}: epoch{epoch + 1}', reasons)
            if epoch in observed_epochs[group]:
                reasons.append(f'{group}: duplicate epoch{epoch + 1}')
            elif metrics is not None:
                observed_epochs[group][epoch] = metrics
            total = UPDATES_PER_EPOCH * (epoch + 1)
            expected_epoch = dict(completed_epochs=epoch + 1, actual_updates=UPDATES_PER_EPOCH,
                skipped_updates=0, total_actual_updates=total, total_skipped_updates=0,
                attempted_updates=total, ema_updates=total,
                fixed_state_unchanged=True, g5_state_unchanged=False)
            if _mismatches(row, expected_epoch):
                reasons.append(f'{group}: invalid epoch{epoch + 1} budget/state')
        last_metrics = observed_epochs[group].get(EPOCHS - 1)
        if (last_metrics is None or observed_final[group] is None
                or not metrics_equal(observed_final[group], last_metrics)):
            reasons.append(f'{group}: final metrics mismatch or missing epoch24 metrics')

        ranks = traces.get(group, [])
        if len(ranks) != 8 or any(len(rows) != UPDATES for rows in ranks):
            reasons.append(f'{group}: incomplete per-rank traces')
        for rank, rows in enumerate(ranks):
            for index, row in enumerate(rows):
                valid = (row.get('rank') == rank and row.get('epoch') == index // UPDATES_PER_EPOCH
                    and row.get('step') == index % UPDATES_PER_EPOCH and row.get('attempt') == index + 1
                    and row.get('optimizer_updated') is True
                    and row.get('optimizer_updates') == row.get('ema_updates') == index + 1
                    and row.get('skipped_updates') == 0 and row.get('nonfinite_gradients') == []
                    and _valid_inputs(row)
                    and all(type(row.get(key)) in (int, float) and math.isfinite(row[key])
                            for key in ('loss', 'grad_norm')))
                if not valid:
                    reasons.append(f'{group}: invalid update/gradient/input trace rank{rank}/attempt{index + 1}')
                    break

        capacity = capacities.get(group, {})
        expected_capacity = dict(status='completed', mode='g5_pair_capacity', capacity_steps=2,
            optimizer_updates=2, ema_updates=2, skipped_updates=0, diagnostics_passed=True,
            total_batch_size=16, training_scale=800, amp_init_scale=256,
            amp_growth_interval=UPDATES + 1, fixed_state_unchanged=True,
            g5_state_unchanged=False, **_head_mode(group))
        bad = _mismatches(capacity, expected_capacity)
        if capacity.get('score_only_control', False) != (group == 'C'):
            bad.append('score_only_control')
        if bad:
            reasons.append(f'{group}: capacity/state preflight failed {bad}')

    attention_traces, control_traces = (traces.get(g, []) for g in GROUPS)
    inputs_equal = (len(attention_traces) == len(control_traces) == 8 and all(
        len(a) == len(b) == UPDATES and all(_valid_inputs(x) and _valid_inputs(y)
            and (x.get('image_ids'), x.get('input_hw')) == (y.get('image_ids'), y.get('input_hw'))
            for x, y in zip(a, b)) for a, b in zip(attention_traces, control_traces)))
    if not inputs_equal:
        reasons.append('Training image order or input sizes differ or are incomplete')

    initial_difference = (delta(observed_initials['attention'], observed_initials['C'])
                          if all(observed_initials.values()) else None)
    epochs = []
    for epoch in range(EPOCHS):
        metrics = {g: observed_epochs[g].get(epoch) for g in GROUPS}
        difference = delta(metrics['attention'], metrics['C']) if all(metrics.values()) else None
        epochs.append(dict(completed_epochs=epoch + 1, metrics=metrics,
            attention_minus_C=difference,
            own_initial_to_epoch={g: delta(metrics[g], observed_initials[g])
                if metrics[g] is not None and observed_initials[g] is not None else None for g in GROUPS},
            difference_change_from_initial=subtract_delta(difference, initial_difference)
                if difference is not None and initial_difference is not None else None))
    best = {}
    for group in GROUPS:
        available = observed_epochs[group]
        if not available:
            best[group] = None
            continue
        epoch = max(sorted(available), key=lambda index: metric_vector(available[index])[0])
        best[group] = dict(completed_epochs=epoch + 1, metrics=available[epoch],
            own_initial_to_epoch=epochs[epoch]['own_initial_to_epoch'][group],
            complete_window=len(available) == EPOCHS)
    return dict(comparable=not reasons, reasons=reasons, seed=0, primary_epoch=EPOCHS,
        delta_units='percentage points', metric_source='same_epoch_ema',
        initial_metrics=observed_initials, initial_attention_minus_C=initial_difference,
        final_status_metrics=observed_final, epochs=epochs, primary=epochs[EPOCHS - 1], best=best,
        all_8ranks_9696steps_image_order_and_sizes_equal=inputs_equal,
        interpretation='One seed, 24 epochs. Initial predictions may differ; each arm must reproduce '
            'its own initialization. Observed metrics remain available when strict comparability fails. '
            'Best epochs are secondary and selected independently by total AP.')


def _read_json(path, reasons):
    try:
        result = json.loads(path.read_text())
        if not isinstance(result, dict):
            raise ValueError('Expected a JSON object')
        return result
    except (OSError, ValueError) as error:
        reasons.append(f'{path}: {error}')
        return {}


def _read_jsonl(path, reasons):
    rows = []
    try:
        with path.open() as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError('Expected a JSON object')
                    rows.append(row)
                except ValueError as error:
                    reasons.append(f'{path}: line {line_number}: {error}')
    except OSError as error:
        reasons.append(f'{path}: {error}')
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-root', type=Path, required=True)
    args = parser.parse_args(argv)
    root, read_errors = args.experiment_root, []
    manifest = _read_json(root / 'manifest.json', read_errors)
    initials, statuses, records, traces, capacities = {}, {}, {}, {}, {}
    for group in GROUPS:
        directory = root / 'results' / group
        initials[group] = _read_json(directory / 'initial_metrics.json', read_errors)
        statuses[group] = _read_json(directory / 'status.json', read_errors)
        records[group] = _read_jsonl(directory / 'metrics.jsonl', read_errors)
        traces[group] = [_read_jsonl(directory / f'pair_trace_rank{rank}.jsonl', read_errors)
                         for rank in range(8)]
        capacities[group] = _read_json(root / 'capacity' / group / 'status.json', read_errors)
    result = compare_runs(manifest, initials, statuses, records, traces, capacities)
    result['reasons'] = read_errors + result['reasons']
    result['comparable'] = not result['reasons']
    (root / 'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(comparable=result['comparable'], reasons=result['reasons'])), flush=True)
    return 0 if result['comparable'] else 4


if __name__ == '__main__':
    sys.exit(main())
