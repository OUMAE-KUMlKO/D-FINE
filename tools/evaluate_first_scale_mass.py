#!/usr/bin/env python3
"""Frozen source84 EMA: shift only first-layer stride8 logits by 0, +.25, -.25."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_boundary_first_sampling import (
    DiagnosticLoader, SamplingCapture, STAGES, _cpu, stage_geometry_records, summarize_sampling,
)
from tools.evaluate_query_content_ablation import METRIC_TOLERANCE, metric_vector
from tools.evaluate_second_sampling import load_component, metric_deviations
from tools.evaluate_query_condition_sampling import reference_enabled_metrics, metric_difference
from tools.query_content_geometry import normalized_target, summarize_geometry

MODES = (('baseline', 0.), ('positive', .25), ('negative', -.25))
LEVELS = (('stride8', slice(0, 3)), ('stride16', slice(3, 9)), ('stride32', slice(9, 12)))
PROBABILITY_TOLERANCE = dict(atol=2e-7, rtol=2e-6)


class FirstScaleMassShift:
    """A removable Linear-output hook; no model parameter or sampling path is edited."""
    def __init__(self, attention, observer=None):
        if (attention.num_heads != 8 or list(attention.num_points_list) != [3, 6, 3]
                or attention.attention_weights.out_features != 96):
            raise ValueError('Expected first cross-attention with eight heads and point layout [3,6,3]')
        self.gamma, self.observer = 0., observer

    def __call__(self, _module, _inputs, output):
        if output.ndim != 3 or output.shape[-1] != 96:
            raise ValueError('Expected attention logits [B,Q,8*12]')
        if self.gamma not in (0., .25, -.25):
            raise ValueError('Only fixed gamma values 0,+0.25,-0.25 are allowed')
        if self.observer is not None:
            self.observer(output)
        if self.gamma == 0.:
            return output
        bias = output.new_zeros((8, 12))
        bias[:, :3] = self.gamma
        return output + bias.flatten()


def compare_scale_mass(baseline, current, gamma):
    checks = {key + '_equal': torch.equal(baseline[key], current[key]) for key in (
        'content', 'boxes_unact', 'selected_indices', 'evidence', 'delta_pixels', 'enc_logits', 'qpos',
        'original_locations', 'locations', 'unshifted_logits')}
    original, changed = baseline['attention_weights'].double(), current['attention_weights'].double()
    checks['weights_finite_nonnegative'] = bool(torch.isfinite(changed).all() and (changed >= 0).all())
    checks['total_mass_one'] = torch.allclose(changed.sum(-1), torch.ones_like(changed[..., 0]), **PROBABILITY_TOLERANCE)
    logits = current['unshifted_logits'].reshape(*changed.shape).clone()
    logits[..., :3] += gamma
    checks['only_requested_logit_bias'] = torch.allclose(
        current['attention_weights'], logits.softmax(-1), **PROBABILITY_TOLERANCE)
    difference = current['output'].double() - baseline['output'].double()
    values = dict(cross_attention_relative_l2=difference.norm(dim=-1) / baseline['output'].double().norm(dim=-1).clamp_min(1e-12),
                  cross_attention_rms=difference.square().mean(-1).sqrt())
    for name, indices in LEVELS:
        old, new = original[..., indices], changed[..., indices]
        old_mass, new_mass = old.sum(-1), new.sum(-1)
        old_conditional = old / old_mass.unsqueeze(-1).clamp_min(1e-12)
        new_conditional = new / new_mass.unsqueeze(-1).clamp_min(1e-12)
        error = (new_conditional - old_conditional).abs()
        checks[name + '_conditional_probabilities_preserved'] = torch.allclose(
            new_conditional, old_conditional, **PROBABILITY_TOLERANCE)
        direction = gamma if name == 'stride8' else -gamma
        checks[name + '_mass_direction'] = bool(((new_mass - old_mass) * direction >= -PROBABILITY_TOLERANCE['atol']).all())
        values[name + '_baseline_mass'] = old_mass.mean(-1)
        values[name + '_mass'] = new_mass.mean(-1)
        values[name + '_mass_change'] = (new_mass - old_mass).mean(-1)
        values[name + '_conditional_max_abs_error'] = error.flatten(2).amax(-1)
    checks['all_diagnostics_finite'] = all(bool(torch.isfinite(value).all()) for value in values.values())
    return checks, values


class ScaleMassCapture(SamplingCapture):
    """Match baseline C coarse queries once and reuse pairs in both interventions."""
    def __init__(self, loader, matcher):
        super().__init__(loader, matcher)
        self.mode, self.gamma = 'baseline', 0.
        self.records = {name: [] for name in ('positive', 'negative')}
        self.batch_checks = {name: [] for name in self.records}
        self.comparison_counts = {name: 0 for name in self.records}
        self.selection_reports = []

    def begin_gamma(self, mode, gamma):
        if (mode, gamma) not in MODES[1:]:
            raise ValueError('Expected one of the two fixed nonzero interventions')
        if self.mode != 'baseline':
            self.selection_reports.append(self.audit.result())
        self.mode, self.gamma = mode, gamma
        self.audit.comparison_batches = 0
        self.audit.begin_disabled()

    def logits(self, output):
        if 'unshifted_logits' in self.current:
            raise ValueError('First-layer logits observed more than once')
        self.current['unshifted_logits'] = _cpu(output)

    def finish(self, _module, _inputs, output):
        index = len(self.reference) if self.mode == 'baseline' else self.comparison_counts[self.mode]
        if self.mode != 'baseline':
            self.comparison_counts[self.mode] += 1
        try:
            current = self.current
            current['final'] = _cpu(output['pred_boxes'])
            current['image_ids'] = [int(target['image_id'].item()) for target in self.loader.targets]
            current['input_size_hw'] = self.loader.input_size_hw
            common = current.pop('common')
            current['enc_logits'] = _cpu(common['pred_logits'])
            if self.mode == 'baseline':
                device = common['pred_boxes'].device
                targets = [{key: value.to(device) for key, value in
                            normalized_target(target, self.loader.input_size_hw).items()}
                           for target in self.loader.targets]
                current['indices'] = [tuple(_cpu(value) for value in pair)
                                      for pair in self.matcher(common, targets)['indices']]
                self.matcher_calls += 1
                current['coarse'] = _cpu(common['pred_boxes'])
                self.reference.append(current)
            else:
                baseline = self.reference[index]
                if baseline['image_ids'] != current['image_ids'] or baseline['input_size_hw'] != current['input_size_hw']:
                    raise ValueError('Intervention image order or input dimensions differ from baseline')
                checks, values = compare_scale_mass(baseline, current, self.gamma)
                self.batch_checks[self.mode].append(checks)
                records = stage_geometry_records(self.loader.targets, self.loader.input_size_hw,
                    baseline['coarse'], baseline, current, baseline['indices'])
                height, width = self.loader.input_size_hw
                small = baseline['coarse'][..., 2] * width * baseline['coarse'][..., 3] * height < 32**2
                for i, record in enumerate(records):
                    record['sampling'] = {key: value[i].tolist() for key, value in values.items()}
                    record['predicted_small'] = small[i].tolist()
                self.records[self.mode].extend(records)
        except Exception as error:
            self.errors.append(f'{self.mode} batch {index}: {type(error).__name__}: {error}')
            if self.mode == 'baseline':
                self.reference.append(None)
        finally:
            self.current = {}

    def result(self):
        selection = self.selection_reports + [self.audit.result()]
        invariants = {mode: {key: all(item[key] for item in rows) for key in rows[0]} if rows else {}
                      for mode, rows in self.batch_checks.items()}
        counts_match = all(len(rows) == self.comparison_counts[mode] == self.matcher_calls > 0
                           for mode, rows in self.batch_checks.items())
        return dict(records=self.records, errors=self.errors, selection=selection,
            matcher_calls=self.matcher_calls, baseline_batches=len(self.reference),
            comparison_batches=self.comparison_counts, input_invariants=invariants,
            passed=not self.errors and counts_match and all(item['passed'] for item in selection)
                and all(all(checks.values()) for checks in invariants.values()))


def validate_source_reference(loaded, reference):
    expected = reference_enabled_metrics(reference)
    if loaded['epoch'] != 83 or loaded['component'] != 'ema.module':
        raise ValueError('Expected source84 epoch83 EMA checkpoint')
    if max(metric_deviations(loaded['expected_metrics'], expected)) > METRIC_TOLERANCE:
        raise ValueError('Source EMA metrics differ from original sampling-enabled reference')
    return expected


@torch.no_grad()
def run(args, report):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate

    reference = json.loads(Path(args.reference_ablation).read_text())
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
    loaded = load_component(model, args.checkpoint, 'ema')
    expected = validate_source_reference(loaded, reference)
    head = model.first_sampling_head
    if (head is None or not model.first_sampling_enabled or head.max_pixels != 2.
            or getattr(head, 'query_projection', None) is not None
            or getattr(model, 'second_sampling_head', None) is not None
            or getattr(model, 'first_weight_head', None) is not None
            or model.frontend.num_queries != 300 or model.frontend.content_head is not None
            or getattr(model, 'requires_gt', False)):
        raise ValueError('Expected unchanged source84 first sampling with no query-condition, second-sampling or point-weight head')
    model.float().to(device).eval().requires_grad_(False)
    criterion = cfg.criterion.to(device).eval()
    loader = DiagnosticLoader(dist_utils.warp_loader(cfg.val_dataloader, shuffle=False))
    if len(loader.loader.dataset) != 548:
        raise ValueError('Expected complete 548-image validation set')
    postprocessor = cfg.postprocessor.to(device)
    capture = ScaleMassCapture(loader, criterion.matcher)
    attention = model.decoder.decoder.layers[0].cross_attn
    shift = FirstScaleMassShift(attention, capture.logits)
    handles = [model.frontend.register_forward_hook(capture.frontend),
               model.decoder.query_pos_head.register_forward_hook(capture.qpos),
               model.register_forward_hook(capture.finish),
               attention.attention_weights.register_forward_hook(shift)]
    previous = model.first_sampling_observer
    model.first_sampling_observer = capture.observe
    report.update(checkpoint_load=loaded, world_size=8, precision='FP32', total_batch_size=32,
        metric_tolerance=METRIC_TOLERANCE, conditional_probability_tolerance=PROBABILITY_TOLERANCE,
        original_first_sampling_preserved=True, inference_uses_gt=False, trained_parameters=0,
        gamma_values={mode: gamma for mode, gamma in MODES}, reference_enabled_metrics=expected,
        assignment='One baseline C coarse-query Hungarian assignment reused across three modes and pre_boxes/first_g5/final',
        geometry_labels=dict(off='gamma=0 baseline', on='comparison gamma'),
        coordinate_system='Four-edge absolute error in original-image pixels; GT area uses original annotations')
    metrics, orders = {}, {}
    try:
        for mode, gamma in MODES:
            if gamma:
                capture.begin_gamma(mode, gamma)
            shift.gamma = gamma
            metrics[mode], _ = evaluate(model, criterion, postprocessor, loader, cfg.evaluator, device,
                                        loaded['epoch'], use_wandb=False)
            orders[mode] = list(loader.image_ids)
            report[mode + '_metrics'] = metrics[mode]
            if not gamma:
                deviations = metric_deviations(metrics[mode], expected)
                reproduced = all(dist_utils.all_gather(max(deviations) <= METRIC_TOLERANCE))
                report.update(baseline_metric_deviations=deviations, baseline_matches_source_enabled=reproduced)
                if not reproduced:
                    raise RuntimeError('Gamma zero failed to reproduce original enabled twelve metrics')
        local = capture.result()
        local.update(rank=dist_utils.get_rank(), image_order_equal=all(order == orders['baseline'] for order in orders.values()))
        gathered = dist_utils.all_gather(local)
        unique = {mode: {} for mode in ('positive', 'negative')}
        counts = {mode: 0 for mode in unique}
        for item in gathered:
            for mode in unique:
                for record in item['records'][mode]:
                    counts[mode] += 1
                    unique[mode].setdefault(record['image_id'], record)
        ordered = {mode: [records[key] for key in sorted(records)] for mode, records in unique.items()}
        checks = dict(all_audits_passed=all(item['passed'] and item['image_order_equal'] for item in gathered),
            full_validation_images=all(len(records) == 548 for records in ordered.values()),
            expected_gt_count=all(sum(record['stages']['final']['total_gt'] for record in records) == 38759
                                  for records in ordered.values()))
        report.update(checks=checks, delta_units='percentage points',
            positive_minus_baseline=metric_difference(metrics['positive'], metrics['baseline']),
            negative_minus_baseline=metric_difference(metrics['negative'], metrics['baseline']),
            unique_images={mode: len(records) for mode, records in ordered.items()}, evaluated_samples=counts,
            padding_samples_removed={mode: counts[mode]-len(records) for mode, records in ordered.items()},
            rank_audits=[{key: value for key, value in item.items() if key != 'records'} for item in gathered])
        if not all(checks.values()):
            raise RuntimeError('Fixed scale-mass intervention or paired geometry audit failed')
        if dist_utils.is_main_process():
            report['geometry'] = {mode: {stage: summarize_geometry([record['stages'][stage] for record in records])
                                        for stage in STAGES} for mode, records in ordered.items()}
            report['sampling'] = {mode: summarize_sampling(records) for mode, records in ordered.items()}
            for summary in report['sampling'].values():
                summary.update(displacement_definition='Every location and original first-sampling offset is exactly preserved',
                    attention_definition='First cross-attention output relative L2 versus gamma=0; scale masses averaged over eight heads per query')
            pairs = Path(args.output).with_suffix('.pairs.json.gz')
            pairs.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(pairs, 'wt', encoding='utf-8') as stream:
                json.dump(ordered, stream, allow_nan=False, separators=(',', ':'))
            report['fixed_pair_records'] = str(pairs.resolve())
        report['passed'] = True
    finally:
        model.first_sampling_observer = previous
        for handle in handles:
            handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--reference-ablation', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = dict(passed=False, checkpoint=str(Path(args.checkpoint).resolve()), config=str(Path(args.config).resolve()),
        reference_ablation=str(Path(args.reference_ablation).resolve()), seed=0,
        interpretation='Frozen source84 EMA, fixed first-layer stride8 logit shifts gamma=0,+0.25,-0.25; no training or GT intervention')
    failed = False
    try:
        run(args, report)
    except Exception as error:
        failed = True
        report.update(passed=False, error=f'{type(error).__name__}: {error}')
        raise
    finally:
        if int(os.environ.get('RANK', 0)) == 0:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            print(json.dumps(dict(passed=report['passed'], output=str(output), error=report.get('error'))), flush=True)
        if failed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
