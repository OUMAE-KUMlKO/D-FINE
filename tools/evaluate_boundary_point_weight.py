#!/usr/bin/env python3
"""Point-weight ON/OFF AP and common-pair geometry with original sampling retained."""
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
from tools.evaluate_query_condition_sampling import reference_enabled_metrics, metric_difference
from tools.probe_boundary_point_weight import mass_tolerance, weight_invariants
from tools.query_content_geometry import normalized_target, summarize_geometry


def conditional_probabilities(weights):
    weights = weights[..., :3].double()
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)


def compare_point_weights(on, off, input_size_hw, include_frontend_hooks=True):
    """Keep all locations and original weights; permit only three-point redistribution."""
    protected = ['content', 'boxes_unact', 'selected_indices', 'evidence', 'delta_pixels',
                 'original_locations', 'locations', 'original_attention_weights']
    if include_frontend_hooks:
        protected += ['enc_logits', 'qpos']
    checks = {key + '_equal': torch.equal(on[key], off[key]) for key in protected}
    checks['off_weight_bias_zero'] = bool((off['weight_bias'] == 0).all())
    checks['off_attention_weights_original'] = torch.equal(off['attention_weights'], off['original_attention_weights'])
    height, width = input_size_hw
    for label, current in (('on', on), ('off', off)):
        local, _ = weight_invariants(current['original_attention_weights'], current['attention_weights'],
                                     current['first_weight_bias'])
        checks.update({label + '_' + key: value for key, value in local.items()})
        checks[label + '_observed_bias_equal'] = torch.equal(current['weight_bias'], current['first_weight_bias'])
        checks[label + '_other_level_locations_original'] = torch.equal(
            current['locations'][..., 3:, :], current['original_locations'][..., 3:, :])
        scale = current['locations'].new_tensor((width, height), dtype=torch.float64)
        displacement = (current['locations'][..., :3, :].double() - current['original_locations'][..., :3, :].double()) * scale
        checks[label + '_original_sampling_preserved'] = bool(
            ((displacement - current['delta_pixels'].double()).abs() <= PIXEL_TOLERANCE).all())
        checks[label + '_sampling_delta_bounded'] = bool(torch.isfinite(current['delta_pixels']).all()
                                                        and (current['delta_pixels'].abs() <= 2.).all())
    old_mass = on['original_attention_weights'][..., :3].double().sum(-1)
    new_mass = on['attention_weights'][..., :3].double().sum(-1)
    bias = on['weight_bias'].double()
    centered = bias - bias.mean(-1, keepdim=True)
    difference = on['output'].double() - off['output'].double()
    probability_change = (conditional_probabilities(on['attention_weights']) -
                          conditional_probabilities(off['attention_weights'])).abs()
    values = dict(
        bias_centered_mean_absolute=centered.abs().mean(dim=(-1, -2)),
        bias_centered_rms=centered.square().mean(dim=(-1, -2)).sqrt(),
        bias_centered_max_absolute=centered.abs().flatten(2).amax(-1),
        bias_saturation_fraction=(bias.abs() >= 1.9).double().mean(dim=(-1, -2)),
        conditional_probability_mean_abs_change=probability_change.mean(dim=(-1, -2)),
        stride8_mass=old_mass.mean(-1),
        stride8_mass_max_abs_error=(new_mass - old_mass).abs().amax(-1),
        cross_attention_relative_l2=difference.norm(dim=-1) / off['output'].double().norm(dim=-1).clamp_min(1e-12),
        cross_attention_rms=difference.square().mean(-1).sqrt())
    checks['all_diagnostics_finite'] = all(bool(torch.isfinite(value).all()) for value in values.values())
    return checks, values


def _statistics(value, lower, upper):
    value = value.detach().cpu().double().flatten()
    return dict(count=value.numel(), sum=float(value.sum()), square_sum=float(value.square().sum()),
        absolute_sum=float(value.abs().sum()), minimum=float(value.min()), maximum=float(value.max()),
        histogram=torch.histc(value, bins=40, min=lower, max=upper).to(torch.int64).tolist())


def point_weight_statistics(bias, original, changed):
    centered = bias.double() - bias.double().mean(-1, keepdim=True)
    probabilities = (conditional_probabilities(original) - conditional_probabilities(changed)).abs()
    return dict(bias=_statistics(bias, -2, 2), bias_centered=_statistics(centered, -4, 4),
        saturation_count=int((bias.abs() >= 1.9).sum()),
        conditional_probability_change_sum=float(probabilities.sum()),
        conditional_probability_count=probabilities.numel(),
        stride8_mass=_statistics(original[..., :3].double().sum(-1), 0, 1))


def _summarize(items, lower, upper):
    count = sum(item['count'] for item in items)
    mean = sum(item['sum'] for item in items) / count
    mean_square = sum(item['square_sum'] for item in items) / count
    return dict(count=count, mean=mean, std=math.sqrt(max(0., mean_square - mean * mean)),
        rms=math.sqrt(mean_square), mean_absolute=sum(item['absolute_sum'] for item in items) / count,
        minimum=min(item['minimum'] for item in items), maximum=max(item['maximum'] for item in items),
        histogram_edges=torch.linspace(lower, upper, 41, dtype=torch.float64).tolist(),
        histogram_counts=[sum(item['histogram'][i] for item in items) for i in range(40)])


def summarize_point_weights(items):
    bias = _summarize([item['bias'] for item in items], -2, 2)
    bias['saturation_fraction_abs_ge_1_9'] = sum(item['saturation_count'] for item in items) / bias['count']
    return dict(bias=bias, bias_centered=_summarize([item['bias_centered'] for item in items], -4, 4),
        centering='Subtract the mean of three point biases within each query/head',
        conditional_probability_mean_absolute_change=sum(item['conditional_probability_change_sum'] for item in items)
            / sum(item['conditional_probability_count'] for item in items),
        stride8_mass=_summarize([item['stride8_mass'] for item in items], 0, 1))


class PointWeightCapture(SamplingCapture):
    """Match ON coarse C queries once; share pairs across both passes and all stages."""
    def observe(self, event, payload):
        super().observe(event, payload)
        try:
            if event == 'sampling_input':
                self.current['weight_bias'] = _cpu(payload['weight_bias'])
            elif event == 'first_attention':
                for key in ('original_attention_weights', 'first_weight_bias'):
                    self.current[key] = _cpu(payload[key])
        except Exception as error:
            self.errors.append(f'{event}: {type(error).__name__}: {error}')

    def finish(self, _module, _inputs, output):
        index = self.comparison_batches if self.disabled else len(self.reference)
        if self.disabled:
            self.comparison_batches += 1
        try:
            current = self.current
            current['final'] = _cpu(output['pred_boxes'])
            current['image_ids'] = [int(target['image_id'].item()) for target in self.loader.targets]
            current['input_size_hw'] = self.loader.input_size_hw
            common = current.pop('common')
            current['enc_logits'] = _cpu(common['pred_logits'])
            if not self.disabled:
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
                reference = self.reference[index]
                if reference['image_ids'] != current['image_ids'] or reference['input_size_hw'] != current['input_size_hw']:
                    raise ValueError('ON/OFF images or input dimensions differ')
                checks, values = compare_point_weights(reference, current, self.loader.input_size_hw)
                self.batch_checks.append(checks)
                records = stage_geometry_records(self.loader.targets, self.loader.input_size_hw,
                    reference['coarse'], current, reference, reference['indices'])
                height, width = self.loader.input_size_hw
                small = reference['coarse'][..., 2] * width * reference['coarse'][..., 3] * height < 32**2
                for i, record in enumerate(records):
                    record['sampling'] = {key: value[i].tolist() for key, value in values.items()}
                    record['predicted_small'] = small[i].tolist()
                    record['point_weights'] = point_weight_statistics(reference['weight_bias'][i],
                        reference['original_attention_weights'][i], reference['attention_weights'][i])
                self.records.extend(records)
        except Exception as error:
            self.errors.append(f'batch {index}: {type(error).__name__}: {error}')
            if not self.disabled:
                self.reference.append(None)
        finally:
            self.current = {}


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
    if (head is None or getattr(head, 'query_projection', None) is not None or not model.first_sampling_enabled
            or getattr(model, 'second_sampling_head', None) is not None or model.frontend.num_queries != 300
            or model.frontend.content_head is not None or getattr(model, 'requires_gt', False)
            or head.max_pixels != 2. or model.first_weight_head is None
            or tuple(model.first_weight_head.projection.weight.shape) != (24, 384)):
        raise ValueError('Expected only new point weighting, original first sampling ON, 300 queries, ±2 pixels and GT-free inference')
    model.float().to(device).eval().requires_grad_(False)
    criterion = cfg.criterion.to(device).eval()
    loader = DiagnosticLoader(dist_utils.warp_loader(cfg.val_dataloader, shuffle=False))
    if len(loader.loader.dataset) != 548:
        raise ValueError('Expected complete 548-image validation set')
    postprocessor = cfg.postprocessor.to(device)
    capture = PointWeightCapture(loader, criterion.matcher)
    handles = [model.frontend.register_forward_hook(capture.frontend),
               model.decoder.query_pos_head.register_forward_hook(capture.qpos),
               model.register_forward_hook(capture.finish)]
    previous = (model.first_sampling_enabled, model.first_weight_enabled, model.first_sampling_observer)
    model.first_sampling_enabled, model.first_sampling_observer = True, capture.observe
    report.update(checkpoint_load=loaded, world_size=8, precision='FP32', total_batch_size=32,
        metric_tolerance=METRIC_TOLERANCE, pixel_tolerance=PIXEL_TOLERANCE,
        mass_tolerance=mass_tolerance(torch.float32), first_sampling_preserved=True,
        reference_checkpoint=reference['checkpoint'], reference_enabled_metrics=expected_off,
        inference_uses_gt=False, max_sampling_delta_pixels=2.,
        assignment='One ON-pass coarse C-query Hungarian assignment reused across ON/OFF and all three stages',
        stage_definitions=dict(pre_boxes='First decoder pre-box before G5', first_g5='After first G5 layer', final='Final decoder boxes'),
        coordinate_system='Geometry errors in original-image pixels; original sampling offsets in input pixels',
        gt_area_source='Original annotation area; small <1024')
    metrics, image_orders = {}, {}
    try:
        for enabled, mode in ((True, 'enabled'), (False, 'disabled')):
            if not enabled:
                capture.begin_disabled()
            model.first_weight_enabled = enabled
            metrics[mode], _ = evaluate(model, criterion, postprocessor, loader, cfg.evaluator, device,
                                        loaded['epoch'], use_wandb=False)
            image_orders[mode] = list(loader.image_ids)
            report[mode + '_metrics'] = metrics[mode]
            expected = loaded['expected_metrics'] if enabled else expected_off
            deviations = metric_deviations(metrics[mode], expected)
            reproduced = all(dist_utils.all_gather(max(deviations) <= METRIC_TOLERANCE))
            report[mode + '_metric_deviations'] = deviations
            report[mode + ('_matches_checkpoint' if enabled else '_matches_source_enabled')] = reproduced
            if not reproduced:
                raise RuntimeError(f'{mode} failed to reproduce all twelve expected metrics')
        local = capture.result()
        local.update(rank=dist_utils.get_rank(), image_order_equal=image_orders['enabled'] == image_orders['disabled'])
        gathered = dist_utils.all_gather(local)
        unique, observed = {}, 0
        for item in gathered:
            for record in item['records']:
                observed += 1
                unique.setdefault(record['image_id'], record)
        ordered = [unique[key] for key in sorted(unique)]
        checks = dict(all_audits_passed=all(item['passed'] and item['image_order_equal'] for item in gathered),
            full_validation_images=len(unique) == 548,
            expected_gt_count=sum(item['stages']['final']['total_gt'] for item in ordered) == 38759)
        report.update(checks=checks, enabled_minus_disabled=metric_difference(metrics['enabled'], metrics['disabled']),
            delta_units='percentage points', unique_images=len(unique), evaluated_samples=observed,
            padding_samples_removed=observed-len(unique),
            rank_audits=[{key: value for key, value in item.items() if key != 'records'} for item in gathered])
        if not all(checks.values()):
            raise RuntimeError('Point-weight protection or fixed-pair geometry audit failed')
        if dist_utils.is_main_process():
            report['point_weights'] = summarize_point_weights([record['point_weights'] for record in ordered])
            report['geometry'] = {stage: summarize_geometry([record['stages'][stage] for record in ordered]) for stage in STAGES}
            report['sampling'] = summarize_sampling(ordered)
            report['sampling'].update(displacement_definition='All sampling locations identical; original first-sampling offsets retained in ON and OFF',
                attention_definition='First cross-attention output before residual/normalization; relative L2 vs point-weight OFF')
            pairs = Path(args.output).with_suffix('.pairs.json.gz')
            pairs.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(pairs, 'wt', encoding='utf-8') as stream:
                json.dump(ordered, stream, allow_nan=False, separators=(',', ':'))
            report['fixed_pair_records'] = str(pairs.resolve())
        report['passed'] = True
    finally:
        for handle in handles:
            handle.remove()
        model.first_sampling_enabled, model.first_weight_enabled, model.first_sampling_observer = previous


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
        interpretation='Only the new first-layer stride8 three-point weight bias changes ON/OFF; original first sampling stays ON')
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
