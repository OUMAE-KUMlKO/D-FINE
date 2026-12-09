#!/usr/bin/env python3
"""Fixed-weight first-layer sampling ON/OFF AP and common-pair stage geometry."""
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
from tools.evaluate_query_content_ablation import (
    ImageIdLoader, METRIC_TOLERANCE, SelectionAudit, load_trained_ema, metric_vector,
    enabled_metric_report as checkpoint_metric_report,
)
from tools.query_content_geometry import (
    image_geometry_record, normalized_target, selected_predictions, summarize_geometry,
)

STAGES = ('pre_boxes', 'first_g5', 'final')
PIXEL_TOLERANCE = 5e-4


def load_component(model, checkpoint_path, component):
    """EMA owns saved metrics; the raw mechanism screen has no EMA target."""
    if component == 'ema':
        return dict(load_trained_ema(model, checkpoint_path), reproduction_required=True)
    if component != 'model':
        raise ValueError('Expected component ema or model')
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('model'), dict):
        raise ValueError('Raw evaluation requires the complete checkpoint model state')
    model.load_state_dict(checkpoint['model'], strict=True)
    return dict(epoch=checkpoint.get('epoch', checkpoint.get('last_epoch')),
                component='model', expected_metrics=None, reproduction_required=False,
                strict_load=True, state_tensors=len(checkpoint['model']))


def install_sampling_scale(model, sampling_scale):
    """Multiply the head's already bounded pixel output, without changing state."""
    if not math.isfinite(sampling_scale) or sampling_scale <= 0:
        raise ValueError('sampling_scale must be finite and positive')
    if sampling_scale == 1.:
        return None
    return model.first_sampling_head.register_forward_hook(
        lambda _module, _inputs, output: output * sampling_scale)


def load_reference_ablation(path, checkpoint_path, component, loaded):
    """Require the original, successfully reproduced epoch-83 EMA ON/OFF run."""
    reference = json.loads(Path(path).read_text())
    source = reference.get('checkpoint_load', {})
    if (reference.get('passed') is not True or reference.get('sampling_scale', 1.) != 1.
            or loaded['epoch'] != 83 or source.get('epoch') != 83
            or component != 'ema' or reference.get('component') != component
            or source.get('component') != loaded['component']
            or loaded['component'] != 'ema.module'
            or not reference.get('checkpoint')
            or Path(reference['checkpoint']).resolve() != Path(checkpoint_path).resolve()
            or reference.get('enabled_matches_checkpoint') is not True):
        raise ValueError('Reference must be a passed alpha=1 epoch-83 EMA ablation of the same checkpoint/component')
    expected = metric_vector(loaded['expected_metrics'])
    enabled = metric_vector(reference.get('enabled_metrics', {}))
    metric_vector(reference.get('disabled_metrics', {}))
    if max(abs(a - b) for a, b in zip(enabled, expected)) > METRIC_TOLERANCE:
        raise ValueError('Reference enabled metrics do not reproduce the checkpoint')
    return reference


def enabled_metric_report(enabled, loaded, sampling_scale=1.):
    required = loaded['reproduction_required'] and sampling_scale == 1.
    return dict(checkpoint_metric_report(enabled, dict(loaded, reproduction_required=required)),
                enabled_reproduction_required=required)


def reference_metric_report(enabled, disabled, reference):
    deviations = [abs(a - b) for a, b in zip(metric_vector(disabled),
                                            metric_vector(reference['disabled_metrics']))]
    differences = [100 * (a - b) for a, b in zip(metric_vector(enabled),
                                               metric_vector(reference['enabled_metrics']))]
    return dict(reference_sampling_scale=1.,
                reference_enabled_metrics=reference['enabled_metrics'],
                reference_disabled_metrics=reference['disabled_metrics'],
                enabled_minus_reference_enabled=dict(zip(('AP', 'AP50', 'AP75', 'APs'), differences[:4]),
                                                      all_12=differences),
                disabled_metric_deviations_from_reference=deviations,
                baseline_reproduced=max(deviations) <= METRIC_TOLERANCE)


def compare_sampling(on, off, input_size_hw, max_sampling_delta_pixels=None):
    """Check protected inputs, then measure the actual first stride-8 locations."""
    checks = {key + '_equal': torch.equal(on[key], off[key]) for key in (
        'content', 'boxes_unact', 'selected_indices', 'evidence', 'qpos',
        'original_locations', 'attention_weights')}
    checks['other_levels_locations_equal'] = torch.equal(
        on['locations'][..., 3:, :], off['locations'][..., 3:, :])
    checks['off_delta_zero'] = bool((off['delta_pixels'] == 0).all())
    checks['off_locations_original'] = torch.equal(off['locations'], off['original_locations'])
    height, width = input_size_hw
    displacement = (on['locations'][..., :3, :] - off['locations'][..., :3, :]).double()
    displacement *= displacement.new_tensor((width, height))
    error = (displacement - on['delta_pixels'].double()).abs()
    checks['actual_delta_matches_requested_pixels'] = bool((error <= PIXEL_TOLERANCE).all())
    if max_sampling_delta_pixels is not None:
        checks['sampling_displacement_within_bound'] = bool(
            (displacement.abs() <= max_sampling_delta_pixels + PIXEL_TOLERANCE).all())
    difference = on['output'].double() - off['output'].double()
    values = dict(
        displacement_l2_px=displacement.norm(dim=-1).mean(dim=(-1, -2)),
        displacement_max_abs_px=displacement.abs().flatten(2).amax(-1),
        displacement_rms_px=displacement.square().flatten(2).mean(-1).sqrt(),
        pixel_conversion_max_error=error.flatten(2).amax(-1),
        cross_attention_relative_l2=difference.norm(dim=-1) / off['output'].double().norm(dim=-1).clamp_min(1e-12),
        cross_attention_rms=difference.square().mean(-1).sqrt())
    checks['all_diagnostics_finite'] = all(bool(torch.isfinite(value).all()) for value in values.values())
    return checks, values


def stage_geometry_records(targets, input_size_hw, coarse, off, on, indices):
    """All stages use the caller's one common coarse-query/GT assignment."""
    return [dict(image_id=int(target['image_id'].item()), stages={
        stage: image_geometry_record(int(target['image_id'].item()), target, input_size_hw,
                                     coarse[i], off[stage][i], on[stage][i], indices[i])
        for stage in STAGES}) for i, target in enumerate(targets)]


class DiagnosticLoader(ImageIdLoader):
    def __iter__(self):
        self.image_ids = []
        for samples, targets in self.loader:
            self.targets = targets
            self.input_size_hw = tuple(samples.shape[-2:])
            self.image_ids.extend(int(target['image_id'].item()) for target in targets)
            yield samples, targets


def _cpu(value):
    return value.detach().cpu().clone()


class SamplingCapture:
    """Observe normal AP passes; match only ON coarse boxes and reuse at every stage."""
    def __init__(self, loader, matcher, max_sampling_delta_pixels=None):
        self.loader, self.matcher = loader, matcher
        self.max_sampling_delta_pixels = max_sampling_delta_pixels
        self.audit = SelectionAudit()
        self.reference, self.records, self.errors, self.batch_checks = [], [], [], []
        self.current = {}
        self.disabled = False
        self.comparison_batches = 0
        self.matcher_calls = 0

    def begin_disabled(self):
        self.disabled = True
        self.audit.begin_disabled()

    def frontend(self, module, inputs, output):
        self.audit(module, inputs, output)
        try:
            self.current['common'] = selected_predictions(output)
        except Exception as error:
            self.errors.append(f'frontend: {type(error).__name__}: {error}')

    def qpos(self, _module, _inputs, output):
        if 'qpos' not in self.current:
            self.current['qpos'] = _cpu(output)

    def observe(self, event, payload):
        try:
            if payload.get('num_denoising', 0) != 0:
                raise ValueError('Validation must contain no denoising queries')
            if event == 'sampling_input':
                for key in ('content', 'boxes_unact', 'selected_indices', 'evidence', 'delta_pixels'):
                    self.current[key] = _cpu(payload[key])
                if tuple(payload['input_size']) != self.loader.input_size_hw:
                    raise ValueError('Observer and loader input sizes differ')
            elif event == 'first_attention':
                for key in ('original_locations', 'locations', 'attention_weights', 'output'):
                    self.current[key] = _cpu(payload[key])
            elif event == 'pre_boxes':
                self.current['pre_boxes'] = _cpu(payload['boxes'])
            elif event == 'layer_boxes' and payload['layer_index'] == 0:
                self.current['first_g5'] = _cpu(payload['boxes'])
        except Exception as error:
            self.errors.append(f'{event}: {type(error).__name__}: {error}')

    def finish(self, _module, _inputs, output):
        index = self.comparison_batches if self.disabled else len(self.reference)
        if self.disabled:
            self.comparison_batches += 1
        try:
            current = self.current
            current['final'] = _cpu(output['pred_boxes'])
            current['image_ids'] = [int(t['image_id'].item()) for t in self.loader.targets]
            current['input_size_hw'] = self.loader.input_size_hw
            common = current.pop('common')
            if not self.disabled:
                device = common['pred_boxes'].device
                targets = [{key: value.to(device) for key, value in
                            normalized_target(t, self.loader.input_size_hw).items()}
                           for t in self.loader.targets]
                current['indices'] = [tuple(_cpu(v) for v in pair)
                                      for pair in self.matcher(common, targets)['indices']]
                self.matcher_calls += 1
                current['coarse'] = _cpu(common['pred_boxes'])
                self.reference.append(current)
            else:
                reference = self.reference[index]
                if (reference['image_ids'] != current['image_ids'] or
                        reference['input_size_hw'] != current['input_size_hw']):
                    raise ValueError('ON/OFF images or input dimensions differ')
                checks, values = compare_sampling(reference, current, self.loader.input_size_hw,
                                                  self.max_sampling_delta_pixels)
                self.batch_checks.append(checks)
                records = stage_geometry_records(self.loader.targets, self.loader.input_size_hw,
                    reference['coarse'], current, reference, reference['indices'])
                height, width = self.loader.input_size_hw
                predicted_small = reference['coarse'][..., 2] * width * reference['coarse'][..., 3] * height < 32**2
                for i, record in enumerate(records):
                    record['sampling'] = {key: value[i].tolist() for key, value in values.items()}
                    record['predicted_small'] = predicted_small[i].tolist()
                self.records.extend(records)
        except Exception as error:
            self.errors.append(f'batch {index}: {type(error).__name__}: {error}')
            if not self.disabled:
                self.reference.append(None)
        finally:
            self.current = {}

    def result(self):
        audit = self.audit.result()
        checks_passed = bool(self.batch_checks) and all(all(item.values()) for item in self.batch_checks)
        return dict(selection=audit, errors=self.errors, records=self.records,
                    matcher_calls=self.matcher_calls, enabled_batches=len(self.reference),
                    disabled_batches=self.comparison_batches,
                    input_invariants={key: all(item[key] for item in self.batch_checks)
                                      for key in self.batch_checks[0]} if self.batch_checks else {},
                    passed=audit['passed'] and not self.errors and checks_passed
                           and len(self.batch_checks) == self.comparison_batches == self.matcher_calls)


def summarize_sampling(records):
    masks = dict(overall=torch.ones(sum(len(x['predicted_small']) for x in records), dtype=torch.bool),
                 predicted_small=torch.tensor([v for x in records for v in x['predicted_small']], dtype=torch.bool))
    groups = {}
    for name, mask in masks.items():
        group = dict(queries=int(mask.sum()))
        for key in records[0]['sampling']:
            values = torch.tensor([v for x in records for v in x['sampling'][key]], dtype=torch.float64)[mask]
            group[key] = (dict(mean=values.mean().item(), median=values.quantile(.5).item(),
                               p90=values.quantile(.9).item(), maximum=values.max().item())
                          if len(values) else dict(mean=None, median=None, p90=None, maximum=None))
        groups[name] = group
    return dict(groups=groups, predicted_small_definition='Original selected coarse box area <32^2 at model input resolution; not GT small',
                displacement_definition='Actual ON minus OFF normalized first-stride8 sampling locations times [input width,height]; input pixels',
                attention_definition='First cross-attention sampled output before outer residual/normalization; querywise relative L2 vs OFF')


@torch.no_grad()
def run(args, report):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate

    sampling_scale = getattr(args, 'sampling_scale', 1.)
    reference_path = getattr(args, 'reference_ablation', None)
    if not math.isfinite(sampling_scale) or sampling_scale <= 0:
        raise ValueError('sampling_scale must be finite and positive')
    if sampling_scale != 1. and not reference_path:
        raise ValueError('Non-unit sampling scale requires --reference-ablation')
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected the original eight-GPU validation layout')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg = YAMLConfig(args.config)
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    if cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0:
        raise ValueError('DDF must remain disabled')
    if cfg.yaml_cfg['val_dataloader']['total_batch_size'] != 32:
        raise ValueError('Expected validation total batch size 32')
    model = cfg.model
    loaded = load_component(model, args.checkpoint, args.component)
    reference = (load_reference_ablation(reference_path, args.checkpoint, args.component, loaded)
                 if reference_path else None)
    if (getattr(model, 'first_sampling_head', None) is None or model.frontend.num_queries != 300
            or model.frontend.content_head is not None or getattr(model, 'requires_gt', False)):
        raise ValueError('Expected first sampling head, 300 queries, no content head and GT-free inference')
    model.float().to(device).eval().requires_grad_(False)
    criterion = cfg.criterion.to(device).eval()
    postprocessor = cfg.postprocessor.to(device)
    loader = DiagnosticLoader(dist_utils.warp_loader(cfg.val_dataloader, shuffle=False))
    if len(loader.loader.dataset) != 548:
        raise ValueError('Expected the complete 548-image validation set')
    maximum_pixels = model.first_sampling_head.max_pixels * sampling_scale
    capture = SamplingCapture(loader, criterion.matcher, maximum_pixels)
    handles = [model.frontend.register_forward_hook(capture.frontend),
               model.decoder.query_pos_head.register_forward_hook(capture.qpos),
               model.register_forward_hook(capture.finish)]
    previous_enabled, previous_observer = model.first_sampling_enabled, model.first_sampling_observer
    model.first_sampling_observer = capture.observe
    report.update(checkpoint_load=loaded, world_size=8, precision='FP32', total_batch_size=32,
                  metric_tolerance=METRIC_TOLERANCE, pixel_tolerance=PIXEL_TOLERANCE,
                  inference_uses_gt=False,
                  assignment='One Hungarian assignment per ON batch from common C-selected coarse boxes and scores; identical pairs at pre_boxes, first_g5 and final, ON/OFF; no rematching',
                  stage_definitions=dict(pre_boxes='First decoder pre_bbox_head output before G5 distribution refinement',
                                         first_g5='First decoder layer boxes after G5 distribution refinement',
                                         final='Final decoder output boxes'),
                  coordinate_system='GT boxes are resized-image XYXY; orig_size is [W,H]; geometry errors use original-image pixels without clipping',
                  gt_area_source='Original annotation target.area; small<1024, medium[1024,9216), large>=9216',
                  sampling_scale=sampling_scale,
                  sampling_scale_placement='Multiply first_sampling_head output after max_pixels * tanh(projection(norm(evidence))); before input-pixel normalization',
                  original_max_sampling_delta_pixels=model.first_sampling_head.max_pixels,
                  max_sampling_delta_pixels=maximum_pixels,
                  reference_ablation=str(Path(reference_path).resolve()) if reference_path else None)
    try:
        scale_handle = install_sampling_scale(model, sampling_scale)
        if scale_handle is not None:
            handles.append(scale_handle)
        model.first_sampling_enabled = True
        enabled, _ = evaluate(model, criterion, postprocessor, loader, cfg.evaluator, device,
                              epoch=loaded['epoch'], use_wandb=False)
        enabled_ids = list(loader.image_ids)
        report['enabled_metrics'] = enabled
        report.update(enabled_metric_report(enabled, loaded, sampling_scale))
        if report['enabled_reproduction_required']:
            reproduced = all(dist_utils.all_gather(report['enabled_matches_checkpoint']))
            report['enabled_matches_checkpoint'] = reproduced
            if not reproduced:
                raise RuntimeError('Enabled EMA did not reproduce saved twelve metrics')
        capture.begin_disabled()
        model.first_sampling_enabled = False
        disabled, _ = evaluate(model, criterion, postprocessor, loader, cfg.evaluator, device,
                               epoch=loaded['epoch'], use_wandb=False)
        report['disabled_metrics'] = disabled
        if reference is not None:
            report.update(reference_metric_report(enabled, disabled, reference))
            report['baseline_reproduced'] = all(dist_utils.all_gather(report['baseline_reproduced']))
            if not report['baseline_reproduced']:
                raise RuntimeError('Disabled baseline did not reproduce reference twelve metrics')
        differences = [100*(a-b) for a, b in zip(metric_vector(enabled), metric_vector(disabled))]
        local = capture.result()
        local.update(rank=dist_utils.get_rank(), image_order_equal=enabled_ids == loader.image_ids)
        gathered = dist_utils.all_gather(local)
        unique = {}
        evaluated_samples = 0
        for item in gathered:
            for record in item['records']:
                evaluated_samples += 1
                unique.setdefault(record['image_id'], record)
        ordered = [unique[key] for key in sorted(unique)]
        checks = dict(all_audits_passed=all(item['passed'] and item['image_order_equal'] for item in gathered),
                      full_validation_images=len(unique) == 548,
                      expected_gt_count=sum(x['stages']['final']['total_gt'] for x in ordered) == 38759)
        report.update(disabled_metrics=disabled, checks=checks,
                      enabled_minus_disabled=dict(zip(('AP', 'AP50', 'AP75', 'APs'), differences[:4]), all_12=differences),
                      delta_units='percentage points', rank_audits=[{key: value for key, value in item.items() if key != 'records'} for item in gathered],
                      unique_images=len(unique), evaluated_samples=evaluated_samples,
                      padding_samples_removed=evaluated_samples-len(unique),
                      deduplication='First rank occurrence of each image_id; every GT counted once')
        if not all(checks.values()):
            raise RuntimeError('Sampling, selection, fixed-pair or complete validation audit failed')
        if dist_utils.is_main_process():
            report['geometry'] = {stage: summarize_geometry([record['stages'][stage] for record in ordered]) for stage in STAGES}
            report['sampling'] = summarize_sampling(ordered)
            pairs_path = Path(args.output).with_suffix('.pairs.json.gz')
            pairs_path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(pairs_path, 'wt', encoding='utf-8') as stream:
                json.dump(ordered, stream, allow_nan=False, separators=(',', ':'))
            report['fixed_pair_records'] = str(pairs_path.resolve())
        report['passed'] = True
    finally:
        for handle in handles:
            handle.remove()
        model.first_sampling_enabled = previous_enabled
        model.first_sampling_observer = previous_observer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--component', choices=('ema', 'model'), default='ema')
    parser.add_argument('--sampling-scale', type=float, default=1.,
                        help='Multiply first head pixel offsets after tanh; default preserves original ON/OFF')
    parser.add_argument('--reference-ablation',
                        help='Original passed epoch-83 EMA alpha=1 ablation.json; required for non-unit scale')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = dict(passed=False, checkpoint=str(Path(args.checkpoint).resolve()),
                  config=str(Path(args.config).resolve()), component=args.component, seed=0,
                  sampling_scale=args.sampling_scale,
                  interpretation='Fixed-weight first decoder stride8 sampling offset ON/OFF; original C selection/content/reference and G5 retained. Raw model is the short-screen mechanism observation; EMA reports the training evaluation protocol.')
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
