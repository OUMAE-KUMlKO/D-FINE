#!/usr/bin/env python3
"""Three-condition query-gate AP, preserved first sampling, and fixed-pair geometry."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_boundary_first_sampling import (
    DiagnosticLoader, SamplingCapture, STAGES, PIXEL_TOLERANCE, _cpu,
    stage_geometry_records, summarize_sampling,
)
from tools.evaluate_query_content_ablation import METRIC_TOLERANCE, metric_vector
from tools.evaluate_second_sampling import load_component, metric_deviations
from tools.probe_query_condition_sampling import MODES, audit_condition
from tools.query_content_geometry import normalized_target, selected_predictions, summarize_geometry


def reference_enabled_metrics(reference):
    source = reference.get('checkpoint_load', {})
    if (reference.get('passed') is not True or source.get('epoch') != 83
            or source.get('component') != 'ema.module' or reference.get('sampling_scale', 1.) != 1.
            or reference.get('enabled_matches_checkpoint') is not True):
        raise ValueError('Expected verified original sampling84 EMA ablation')
    expected = reference.get('enabled_metrics', {})
    metric_vector(expected)
    return expected


def compare_conditions(normal, other, input_size_hw, max_pixels=2.):
    """Condition OFF retains nonzero original offsets; compare their difference."""
    checks = {key + '_equal': torch.equal(normal[key], other[key]) for key in (
        'content', 'boxes_unact', 'selected_indices', 'enc_logits', 'evidence', 'qpos',
        'original_locations', 'attention_weights')}
    checks['other_levels_locations_equal'] = torch.equal(normal['locations'][..., 3:, :], other['locations'][..., 3:, :])
    height, width = input_size_hw
    scale = normal['locations'].new_tensor((width, height), dtype=torch.float64)
    displacement = (normal['locations'][..., :3, :].double() - other['locations'][..., :3, :].double()) * scale
    requested = normal['delta_pixels'].double() - other['delta_pixels'].double()
    error = (displacement - requested).abs()
    checks['actual_delta_matches_requested_difference'] = bool((error <= PIXEL_TOLERANCE).all())
    for label, current in (('normal', normal), ('comparison', other)):
        actual = (current['locations'][..., :3, :].double() - current['original_locations'][..., :3, :].double()) * scale
        checks[label + '_delta_within_bound'] = bool(torch.isfinite(current['delta_pixels']).all()) and bool(
            (current['delta_pixels'].abs() <= max_pixels).all())
        checks[label + '_actual_locations_match_delta'] = bool(
            ((actual - current['delta_pixels'].double()).abs() <= PIXEL_TOLERANCE).all())
        checks[label + '_other_levels_original'] = torch.equal(current['locations'][..., 3:, :], current['original_locations'][..., 3:, :])
    difference = normal['output'].double() - other['output'].double()
    values = dict(displacement_l2_px=displacement.norm(dim=-1).mean(dim=(-1, -2)),
                  displacement_max_abs_px=displacement.abs().flatten(2).amax(-1),
                  displacement_rms_px=displacement.square().flatten(2).mean(-1).sqrt(),
                  pixel_conversion_max_error=error.flatten(2).amax(-1),
                  cross_attention_relative_l2=difference.norm(dim=-1) / other['output'].double().norm(dim=-1).clamp_min(1e-12),
                  cross_attention_rms=difference.square().mean(-1).sqrt())
    checks['all_diagnostics_finite'] = all(bool(torch.isfinite(v).all()) for v in values.values())
    return checks, values


def gate_statistics(gate):
    values = gate.detach().cpu().double().flatten()
    return dict(count=values.numel(), sum=float(values.sum()), square_sum=float(values.square().sum()),
                absolute_deviation_sum=float((values - 1).abs().sum()), minimum=float(values.min()),
                maximum=float(values.max()), nonunit_count=int((values != 1).sum()),
                histogram=torch.histc(values, bins=40, min=0, max=2).to(torch.int64).tolist())


def summarize_gates(items):
    count = sum(x['count'] for x in items)
    mean = sum(x['sum'] for x in items) / count
    variance = max(0., sum(x['square_sum'] for x in items) / count - mean * mean)
    return dict(count=count, mean=mean, std=math.sqrt(variance),
                minimum=min(x['minimum'] for x in items), maximum=max(x['maximum'] for x in items),
                mean_absolute_deviation_from_one=sum(x['absolute_deviation_sum'] for x in items) / count,
                nonunit_fraction=sum(x['nonunit_count'] for x in items) / count,
                histogram_edges=torch.linspace(0, 2, 41, dtype=torch.float64).tolist(),
                histogram_counts=[sum(x['histogram'][i] for x in items) for i in range(40)])


class ConditionSamplingCapture(SamplingCapture):
    """Match normal coarse queries once, sharing those pairs in both later passes."""
    def __init__(self, loader, matcher):
        super().__init__(loader, matcher)
        self.mode = 'normal'
        self.records = {mode: [] for mode in ('off', 'shuffle')}
        self.batch_checks = {mode: [] for mode in ('off', 'shuffle')}
        self.comparison_counts = dict(off=0, shuffle=0)
        self.gate_records = []
        self.shuffle_permutation = None

    def begin_condition(self, mode):
        if mode not in ('off', 'shuffle'):
            raise ValueError('Expected comparison mode off or shuffle')
        self.mode = mode

    def frontend(self, _module, _inputs, output):
        try:
            self.current['common'] = selected_predictions(output)
            self.current['enc_logits'] = _cpu(output['enc_logits'])
        except Exception as error:
            self.errors.append(f'frontend: {type(error).__name__}: {error}')

    def observe_condition(self, payload):
        try:
            if payload['original_query'].requires_grad or payload['condition_query'].requires_grad:
                raise ValueError('Condition query was not detached')
            if payload['mode'] != self.mode:
                raise ValueError('Observed condition mode differs from requested pass')
            if 'condition' in self.current:
                raise ValueError('Duplicate condition observation')
            self.current['condition'] = {k: _cpu(v) if isinstance(v, torch.Tensor) else v for k, v in payload.items()}
            if self.mode == 'shuffle':
                permutation = self.current['condition']['permutation']
                if self.shuffle_permutation is None:
                    self.shuffle_permutation = permutation
                elif not torch.equal(self.shuffle_permutation, permutation):
                    raise ValueError('Shuffle permutation must be deterministic across batches')
        except Exception as error:
            self.errors.append(f'condition: {type(error).__name__}: {error}')

    def finish(self, _module, _inputs, output):
        index = len(self.reference) if self.mode == 'normal' else self.comparison_counts[self.mode]
        if self.mode != 'normal':
            self.comparison_counts[self.mode] += 1
        try:
            current = self.current
            current['final'] = _cpu(output['pred_boxes'])
            current['image_ids'] = [int(t['image_id'].item()) for t in self.loader.targets]
            current['input_size_hw'] = self.loader.input_size_hw
            condition = current.pop('condition')
            audit_condition(condition, current['content'])
            gates = [gate_statistics(gate) for gate in condition['gate']]
            common = current.pop('common')
            if self.mode == 'normal':
                device = common['pred_boxes'].device
                targets = [{k: v.to(device) for k, v in normalized_target(t, self.loader.input_size_hw).items()}
                           for t in self.loader.targets]
                current['indices'] = [tuple(_cpu(v) for v in pair) for pair in self.matcher(common, targets)['indices']]
                self.matcher_calls += 1
                current['coarse'] = _cpu(common['pred_boxes'])
                self.reference.append(current)
                self.gate_records.extend(dict(image_id=image_id, gate=gate) for image_id, gate in zip(current['image_ids'], gates))
            else:
                reference = self.reference[index]
                if reference['image_ids'] != current['image_ids'] or reference['input_size_hw'] != current['input_size_hw']:
                    raise ValueError('Condition image order or sizes differ')
                checks, values = compare_conditions(reference, current, self.loader.input_size_hw)
                self.batch_checks[self.mode].append(checks)
                records = stage_geometry_records(self.loader.targets, self.loader.input_size_hw,
                    reference['coarse'], current, reference, reference['indices'])
                height, width = self.loader.input_size_hw
                small = reference['coarse'][..., 2] * width * reference['coarse'][..., 3] * height < 32**2
                for i, record in enumerate(records):
                    record.update(sampling={k: v[i].tolist() for k, v in values.items()},
                                  predicted_small=small[i].tolist(), gate=gates[i])
                self.records[self.mode].extend(records)
        except Exception as error:
            self.errors.append(f'{self.mode} batch {index}: {type(error).__name__}: {error}')
            if self.mode == 'normal':
                self.reference.append(None)
        finally:
            self.current = {}

    def result(self):
        invariants = {mode: {key: all(item[key] for item in checks) for key in checks[0]} if checks else {}
                      for mode, checks in self.batch_checks.items()}
        counts_match = self.matcher_calls == len(self.reference) > 0 and all(
            len(self.batch_checks[mode]) == self.comparison_counts[mode] == self.matcher_calls for mode in ('off', 'shuffle'))
        return dict(errors=self.errors, records=self.records, normal_gates=self.gate_records,
                    matcher_calls=self.matcher_calls, normal_batches=len(self.reference),
                    comparison_batches=self.comparison_counts, input_invariants=invariants,
                    passed=not self.errors and counts_match and all(all(x.values()) for x in invariants.values()))


def metric_difference(left, right):
    values = [100 * (a - b) for a, b in zip(metric_vector(left), metric_vector(right))]
    return dict(zip(('AP', 'AP50', 'AP75', 'APs'), values[:4]), all_12=values)


@torch.no_grad()
def run(args, report):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate

    reference = json.loads(Path(args.reference_ablation).read_text())
    expected_off = reference_enabled_metrics(reference)
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected eight GPU validation processes')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg = YAMLConfig(args.config)
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    if cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0:
        raise ValueError('DDF must remain off')
    if cfg.yaml_cfg['val_dataloader']['total_batch_size'] != 32:
        raise ValueError('Expected validation batch32')
    model = cfg.model
    loaded = load_component(model, args.checkpoint, args.component)
    head = model.first_sampling_head
    if (head is None or getattr(head, 'query_projection', None) is None or not model.first_sampling_enabled
            or getattr(model, 'second_sampling_head', None) is not None or model.frontend.num_queries != 300
            or model.frontend.content_head is not None or getattr(model, 'requires_gt', False)
            or head.max_pixels != 2.):
        raise ValueError('Expected query-conditioned first sampling only, 300 queries, ±2 pixels and GT-free inference')
    model.float().to(device).eval().requires_grad_(False)
    criterion = cfg.criterion.to(device).eval()
    loader = DiagnosticLoader(dist_utils.warp_loader(cfg.val_dataloader, shuffle=False))
    if len(loader.loader.dataset) != 548:
        raise ValueError('Expected complete 548-image validation set')
    postprocessor = cfg.postprocessor.to(device)
    capture = ConditionSamplingCapture(loader, criterion.matcher)
    handles = [model.frontend.register_forward_hook(capture.frontend),
               model.decoder.query_pos_head.register_forward_hook(capture.qpos),
               model.register_forward_hook(capture.finish)]
    previous = (model.first_sampling_enabled, model.first_sampling_observer, head.condition_mode, head.condition_observer)
    model.first_sampling_enabled, model.first_sampling_observer = True, capture.observe
    head.condition_observer = capture.observe_condition
    report.update(checkpoint_load=loaded, world_size=8, precision='FP32', total_batch_size=32,
        metric_tolerance=METRIC_TOLERANCE, pixel_tolerance=PIXEL_TOLERANCE, first_sampling_preserved=True,
        reference_checkpoint=reference['checkpoint'], reference_enabled_metrics=expected_off,
        inference_uses_gt=False, max_sampling_delta_pixels=2., shuffle_seed=0,
        assignment='One normal-pass coarse-query Hungarian assignment, reused across all three conditions and stages',
        stage_definitions=dict(pre_boxes='First decoder pre-box before G5', first_g5='After first G5 layer', final='Final decoder boxes'),
        coordinate_system='Geometry errors in original-image pixels; sampling displacements in input pixels',
        gt_area_source='Original annotation area; small <1024')
    metrics, image_orders = {}, {}
    try:
        for mode in MODES:
            if mode != 'normal':
                capture.begin_condition(mode)
            head.condition_mode = mode
            metrics[mode], _ = evaluate(model, criterion, postprocessor, loader, cfg.evaluator, device,
                                        loaded['epoch'], use_wandb=False)
            image_orders[mode] = list(loader.image_ids)
            report[mode + '_metrics'] = metrics[mode]
            if mode in ('normal', 'off'):
                expected = loaded['expected_metrics'] if mode == 'normal' else expected_off
                deviations = metric_deviations(metrics[mode], expected)
                reproduced = all(dist_utils.all_gather(max(deviations) <= METRIC_TOLERANCE))
                report[mode + '_metric_deviations'] = deviations
                report[mode + ('_matches_checkpoint' if mode == 'normal' else '_matches_source_enabled')] = reproduced
                if not reproduced:
                    raise RuntimeError(f'{mode} failed to reproduce all twelve expected metrics')
        local = capture.result()
        local.update(rank=dist_utils.get_rank(), image_order_equal=all(x == image_orders['normal'] for x in image_orders.values()))
        gathered = dist_utils.all_gather(local)
        unique = {mode: {} for mode in ('off', 'shuffle')}
        normal_gates = {}
        observed = 0
        for item in gathered:
            for record in item['normal_gates']:
                normal_gates.setdefault(record['image_id'], record['gate'])
            for mode in unique:
                for record in item['records'][mode]:
                    if mode == 'off':
                        observed += 1
                    unique[mode].setdefault(record['image_id'], record)
        ordered = {mode: [records[key] for key in sorted(records)] for mode, records in unique.items()}
        checks = dict(all_audits_passed=all(x['passed'] and x['image_order_equal'] for x in gathered),
                      full_validation_images=all(len(x) == 548 for x in unique.values()) and len(normal_gates) == 548,
                      expected_gt_count=all(sum(x['stages']['final']['total_gt'] for x in rows) == 38759 for rows in ordered.values()))
        report.update(checks=checks, normal_minus_off=metric_difference(metrics['normal'], metrics['off']),
            normal_minus_shuffle=metric_difference(metrics['normal'], metrics['shuffle']), delta_units='percentage points',
            unique_images=len(normal_gates), evaluated_samples=observed, padding_samples_removed=observed-len(normal_gates),
            rank_audits=[{k: v for k, v in x.items() if k not in ('records', 'normal_gates')} for x in gathered])
        if not all(checks.values()):
            raise RuntimeError('Query-condition sampling or fixed-pair audit failed')
        if dist_utils.is_main_process():
            report['gate'] = dict(normal=summarize_gates(list(normal_gates.values())),
                                  **{mode: summarize_gates([r['gate'] for r in rows]) for mode, rows in ordered.items()})
            report['geometry'] = {'normal_vs_' + mode: {stage: summarize_geometry([r['stages'][stage] for r in rows])
                                                       for stage in STAGES} for mode, rows in ordered.items()}
            report['sampling'] = {}
            for mode, rows in ordered.items():
                summary = summarize_sampling(rows)
                summary.update(displacement_definition=f'Actual normal minus {mode} stride8 locations times input [width,height]; both offsets retained',
                               attention_definition=f'First cross-attention output before residual/normalization; relative L2 vs {mode}')
                report['sampling']['normal_vs_' + mode] = summary
            report['geometry_condition_labels'] = dict(on='normal', off='comparison condition named in the enclosing key')
            pairs = Path(args.output).with_suffix('.pairs.json.gz')
            pairs.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(pairs, 'wt', encoding='utf-8') as stream:
                json.dump({'normal_vs_' + mode: rows for mode, rows in ordered.items()}, stream, allow_nan=False, separators=(',', ':'))
            report['fixed_pair_records'] = str(pairs.resolve())
        report['passed'] = True
    finally:
        for handle in handles:
            handle.remove()
        model.first_sampling_enabled, model.first_sampling_observer, head.condition_mode, head.condition_observer = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--component', choices=('ema', 'model'), default='ema')
    parser.add_argument('--reference-ablation', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = dict(passed=False, checkpoint=str(Path(args.checkpoint).resolve()), config=str(Path(args.config).resolve()),
        component=args.component, reference_ablation=str(Path(args.reference_ablation).resolve()), seed=0,
        interpretation='Only the new query gate changes: normal, unit-gate OFF, or within-image query shuffle; original first sampling stays ON')
    failed = False
    try:
        run(args, report)
    except Exception as error:
        failed = True
        report.update(passed=False, error=f'{type(error).__name__}: {error}')
        raise
    finally:
        if int(os.environ.get('RANK', 0)) == 0:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            print(json.dumps(dict(passed=report['passed'], output=str(path), error=report.get('error'))), flush=True)
        if failed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
