#!/usr/bin/env python3
"""Gate content residual strength by predicted coarse-box size in input pixels."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_query_content_ablation import load_trained_ema, metric_vector, METRIC_TOLERANCE
from tools.evaluate_query_content_scale import metric_delta
from tools.query_content_geometry import (
    image_geometry_record, normalized_target, selected_predictions, summarize_geometry,
)

THRESHOLDS = (None, 16., 24., 32.)
ENHANCED_ALPHA = 1.5


def coarse_size_gate(boxes, input_size_hw, threshold):
    """Only predicted normalized CXCYWH and actual input H/W determine the gate."""
    height, width = input_size_hw
    size = (boxes[..., 2:] * boxes.new_tensor((width, height))).prod(-1).sqrt()
    mask = torch.zeros_like(size, dtype=torch.bool) if threshold is None else size < threshold
    return size, mask


class ConditionedCaptureModel(nn.Module):
    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.threshold = None
        self.previous_enabled = detector.frontend.content_enabled
        detector.frontend.content_enabled = True
        self.frontend_handle = detector.frontend.register_forward_hook(self.gate_and_capture)
        self.current_front = self.current_common = self.current_boxes = None
        self.current_gate = self.current_equivalent_side = None

    def gate_and_capture(self, module, inputs, output):
        pool = output['pool']
        common = selected_predictions(output)
        side, gate = coarse_size_gate(common['pred_boxes'], self.input_size_hw, self.threshold)
        if self.threshold is not None:
            # Rebuild from the original detached query, avoiding subtraction roundoff.
            selected = pool['selected_local']
            base = pool['memory'].gather(1, selected[..., None].expand(
                -1, -1, pool['memory'].shape[-1])).detach()
            enhanced = base + ENHANCED_ALPHA * pool['content_delta']
            output['content'] = torch.where(gate[..., None], enhanced, output['content'])
        self.current_gate = gate.detach().cpu().clone()
        self.current_equivalent_side = side.detach().cpu().clone()
        self.current_front = {
            key: value.detach().cpu().clone() for key, value in dict(
                selected_indices=pool['ids'].gather(1, pool['selected_local']),
                boxes_unact=output['boxes_unact'], enc_logits=output['enc_logits']).items()}
        self.current_common = {key: value.cpu().clone() for key, value in common.items()}
        return output

    def forward(self, samples):
        self.input_size_hw = tuple(samples.shape[-2:])
        self.current_front = self.current_common = None
        self.current_gate = self.current_equivalent_side = None
        outputs = self.detector(samples)
        self.current_boxes = outputs['pred_boxes'].detach().cpu().clone()
        return outputs

    def close(self):
        self.frontend_handle.remove()
        self.detector.frontend.content_enabled = self.previous_enabled


class ConditionedGeometryLoader:
    """Observe completed batches; one baseline assignment, no GT in inference."""
    def __init__(self, loader, model, matcher, device):
        self.loader, self.model, self.matcher, self.device = loader, model, matcher, device
        self.sampler = loader.sampler
        self.baseline = []
        self.total_matcher_calls = 0

    def __len__(self):
        return len(self.loader)

    def begin(self, threshold):
        self.threshold = self.model.threshold = threshold
        self.records, self.errors, self.image_ids = [], [], []
        self.matcher_calls = self.batches = 0
        self.mismatches = dict(selected_indices=0, boxes_unact=0, enc_logits=0)
        if threshold is None:
            self.baseline = []

    def __iter__(self):
        for index, (samples, targets) in enumerate(self.loader):
            yield samples, targets
            self.observe(index, targets, tuple(samples.shape[-2:]))

    @torch.no_grad()
    def observe(self, index, targets, input_size):
        self.batches += 1
        ids = [int(t['image_id'].item()) for t in targets]
        self.image_ids.extend(ids)
        if (self.model.current_front is None or self.model.current_common is None
                or self.model.current_gate is None):
            self.errors.append(f'batch {index}: missing frontend output')
            return
        if self.threshold is None:
            common = self.model.current_common
            match_targets = [{key: value.to(self.device) for key, value in
                              normalized_target(t, input_size).items()} for t in targets]
            indices = self.matcher({key: value.to(self.device) for key, value in common.items()},
                                   match_targets)['indices']
            self.matcher_calls += 1
            self.total_matcher_calls += 1
            baseline = dict(ids=ids, input_size=input_size, front=self.model.current_front,
                            common=common, boxes=self.model.current_boxes,
                            indices=[(q.cpu().clone(), g.cpu().clone()) for q, g in indices])
            self.baseline.append(baseline)
        else:
            if index >= len(self.baseline):
                self.errors.append(f'batch {index}: no alpha1 reference')
                return
            baseline = self.baseline[index]
            if ids != baseline['ids'] or input_size != baseline['input_size']:
                self.errors.append(f'batch {index}: image order or input size changed')
                return
            for key in self.mismatches:
                self.mismatches[key] += int(not torch.equal(
                    self.model.current_front[key], baseline['front'][key]))
        for i, target in enumerate(targets):
            record = image_geometry_record(
                ids[i], target, input_size, baseline['common']['pred_boxes'][i],
                baseline['boxes'][i], self.model.current_boxes[i], baseline['indices'][i])
            record.update(gate_mask=self.model.current_gate[i].tolist(),
                          equivalent_side_input_px=self.model.current_equivalent_side[i].tolist())
            self.records.append(record)

    def audit_result(self):
        expected_calls = len(self.loader) if self.threshold is None else 0
        passed = (not self.errors and not any(self.mismatches.values())
                  and self.batches == len(self.loader) == len(self.baseline)
                  and self.matcher_calls == expected_calls)
        return dict(passed=passed, threshold_input_px=self.threshold, batches=self.batches,
                    baseline_batches=len(self.baseline), matcher_calls=self.matcher_calls,
                    total_matcher_calls=self.total_matcher_calls,
                    mismatched_batches=dict(self.mismatches), errors=list(self.errors))


def summarize_gating(records):
    """Describe gates with fixed coarse assignments, not final rematching/GT gating."""
    total = enhanced = matched = enhanced_matched = 0
    groups = {name: dict(matched_gt=0, enhanced_matched_gt=0, total_gt=0)
              for name in ('small', 'medium', 'large')}
    for record in records:
        gate = record['gate_mask']
        total += len(gate)
        enhanced += sum(gate)
        matched += len(record['query_indices'])
        for name, count in record['gt_size_counts'].items():
            groups[name]['total_gt'] += count
        for query, area in zip(record['query_indices'], record['matched_gt_area']):
            name = 'small' if area < 1024 else 'medium' if area < 9216 else 'large'
            groups[name]['matched_gt'] += 1
            groups[name]['enhanced_matched_gt'] += int(gate[query])
            enhanced_matched += int(gate[query])
    percent = lambda numerator, denominator: 100 * numerator / denominator if denominator else None
    for group in groups.values():
        count = group['enhanced_matched_gt']
        group.update(enhanced_matched_percent=percent(count, group['matched_gt']),
                     percent_of_enhanced_matches=percent(count, enhanced_matched))
    return dict(total_queries=total, enhanced_queries=enhanced,
                enhanced_query_percent=percent(enhanced, total),
                matched_queries=matched, enhanced_matched_queries=enhanced_matched,
                enhanced_unmatched_queries=enhanced-enhanced_matched,
                matched_gt_groups=groups,
                interpretation='GT size is original annotation area and is used only after inference; '
                'matched/unmatched refer to the single common coarse-query Hungarian assignment')


def run(args, report):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate

    dist_utils.setup_distributed(seed=args.seed)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected the original eight-GPU evaluation layout')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg = YAMLConfig(args.config)
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    if cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0:
        raise ValueError('DDF must remain disabled')
    if cfg.yaml_cfg['val_dataloader']['total_batch_size'] != 32:
        raise ValueError('Expected validation total batch size 32')
    detector = cfg.model
    loaded = load_trained_ema(detector, args.checkpoint)
    if detector.frontend.content_head is None or detector.frontend.num_queries != 300:
        raise ValueError('Expected the trained content head and 300 decoder queries')
    model = ConditionedCaptureModel(detector).to(device).eval().requires_grad_(False)
    criterion = cfg.criterion.to(device).eval()
    postprocessor = cfg.postprocessor.to(device)
    original_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    if len(original_loader.dataset) != 548:
        raise ValueError('Expected all 548 validation images')
    loader = ConditionedGeometryLoader(original_loader, model, criterion.matcher, device)
    evaluator = cfg.evaluator
    thresholds = (None, *args.thresholds)
    report.update(checkpoint_load=loaded, thresholds_input_px=list(thresholds[1:]),
                  enhanced_alpha=ENHANCED_ALPHA, default_alpha=1., world_size=8, precision='FP32',
                  gate_rule='sqrt((coarse_w * input_width) * (coarse_h * input_height)) < threshold',
                  validation_batch_size=32, metric_tolerance=METRIC_TOLERANCE,
                  assignment='One baseline-alpha1 coarse-query Hungarian match per batch; reused for every threshold',
                  geometry_reference_alpha=1., inference_uses_gt=False, results={})
    try:
        for threshold in thresholds:
            key = 'baseline' if threshold is None else f'threshold{int(threshold)}'
            loader.begin(threshold)
            metrics, _ = evaluate(model, criterion, postprocessor, loader, evaluator, device,
                                  epoch=loaded['epoch'], use_wandb=False)
            values = metric_vector(metrics)
            local = dict(rank=dist_utils.get_rank(), records=loader.records,
                         image_ids=loader.image_ids, **loader.audit_result())
            gathered = dist_utils.all_gather(local)
            unique = {}
            samples = 0
            for item in gathered:
                samples += len(item['image_ids'])
                for record in item['records']:
                    unique.setdefault(record['image_id'], record)
            checks = dict(all_fixed_assignment_audits_passed=all(x['passed'] for x in gathered),
                          full_validation_images=len(unique) == 548,
                          expected_gt_count=sum(x['total_gt'] for x in unique.values()) == 38759)
            item = dict(metrics=metrics, threshold_input_px=threshold, checks=checks,
                        unique_images=len(unique), evaluated_samples=samples,
                        padding_samples_removed=samples-len(unique),
                        rank_audits=[{k: v for k, v in x.items() if k not in ('records', 'image_ids')}
                                     for x in gathered])
            if threshold is None:
                expected = metric_vector(loaded['expected_metrics'])
                deviations = [abs(a-b) for a, b in zip(values, expected)]
                matches = all(dist_utils.all_gather(max(deviations) <= METRIC_TOLERANCE))
                item['metric_reproduction'] = dict(passed=matches, deviations=deviations,
                                                   source='checkpoint')
                checks['baseline_metrics_match'] = matches
            report['results'][key] = item
            if not all(checks.values()):
                raise RuntimeError(f'{key}: metrics, assignment or complete-dataset check failed')
            if dist_utils.is_main_process():
                ordered = [unique[i] for i in sorted(unique)]
                item['geometry'] = summarize_geometry(ordered)
                item['gating_summary'] = summarize_gating(ordered)
                pairs = Path(args.output).with_name(f'{Path(args.output).stem}.{key}.pairs.json.gz')
                pairs.parent.mkdir(parents=True, exist_ok=True)
                with gzip.open(pairs, 'wt', encoding='utf-8') as stream:
                    json.dump(ordered, stream, allow_nan=False, separators=(',', ':'))
                item['fixed_pair_records'] = str(pairs.resolve())
                print(json.dumps(dict(setting=key, metrics=metrics, checks=checks)), flush=True)
        for item in report['results'].values():
            item['relative_to_baseline'] = metric_delta(item['metrics'], report['results']['baseline']['metrics'])
        report.update(passed=True, delta_units='percentage points for AP metrics; raw IoU and original '
                      'pixels for geometry', model_parameter_updates=0,
                      interpretation='Inference conditioning on fixed weights; final geometry is compared '
                      'to alpha1 with the same coarse-query assignment')
    finally:
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--thresholds', type=int, nargs='+', choices=(16, 24, 32),
                        default=list(THRESHOLDS[1:]),
                        help='Predeclared thresholds to evaluate after the alpha1 baseline')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = dict(passed=False, checkpoint=str(Path(args.checkpoint).resolve()), seed=args.seed,
                  config=str(Path(args.config).resolve()))
    failed = False
    try:
        run(args, report)
    except Exception as error:
        failed = True
        report['passed'] = False
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if int(os.environ.get('RANK', 0)) == 0:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            print(json.dumps(dict(passed=report['passed'], output=str(output),
                                  error=report.get('error'))), flush=True)
        if failed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
