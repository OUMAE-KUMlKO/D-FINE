#!/usr/bin/env python3
"""Scan content residual strength with COCO and one fixed coarse-query assignment."""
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
from tools.query_content_geometry import (
    image_geometry_record, normalized_target, selected_predictions, summarize_geometry,
)

ALPHAS = (0., 1., .5, 1.5)


class ResidualScale:
    """Scale the head output before its addition to the original query."""
    alpha = 1.

    def __call__(self, module, inputs, output):
        if self.alpha == 1.:
            return output
        if self.alpha == 0.:
            return torch.zeros_like(output)
        return output * self.alpha


class ScaleCaptureModel(nn.Module):
    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.scale = ResidualScale()
        self.previous_enabled = detector.frontend.content_enabled
        detector.frontend.content_enabled = True
        self.head_handle = detector.frontend.content_head.register_forward_hook(self.scale)
        self.frontend_handle = detector.frontend.register_forward_hook(self.capture)
        self.current_front = self.current_common = self.current_boxes = None

    def capture(self, module, inputs, output):
        pool = output['pool']
        self.current_front = {
            key: value.detach().cpu().clone() for key, value in dict(
                selected_indices=pool['ids'].gather(1, pool['selected_local']),
                boxes_unact=output['boxes_unact'], enc_logits=output['enc_logits']).items()}
        self.current_common = {key: value.cpu().clone()
                               for key, value in selected_predictions(output).items()}

    def forward(self, samples):
        self.current_front = self.current_common = None
        outputs = self.detector(samples)
        self.current_boxes = outputs['pred_boxes'].detach().cpu().clone()
        return outputs

    def close(self):
        self.head_handle.remove()
        self.frontend_handle.remove()
        self.detector.frontend.content_enabled = self.previous_enabled


class GeometryLoader:
    """Observe each finished evaluation batch; GT never enters detector.forward."""
    def __init__(self, loader, model, matcher, device):
        self.loader, self.model, self.matcher, self.device = loader, model, matcher, device
        self.sampler = loader.sampler
        self.baseline = []
        self.total_matcher_calls = 0

    def __len__(self):
        return len(self.loader)

    def begin(self, alpha):
        self.alpha = alpha
        self.model.scale.alpha = alpha
        self.records, self.errors, self.image_ids = [], [], []
        self.matcher_calls = self.batches = 0
        self.mismatches = dict(selected_indices=0, boxes_unact=0, enc_logits=0)
        if alpha == 0.:
            self.baseline = []

    def __iter__(self):
        for index, (samples, targets) in enumerate(self.loader):
            # evaluate consumes this batch and calls the detector with images only.
            yield samples, targets
            self.observe(index, targets, tuple(samples.shape[-2:]))

    @torch.no_grad()
    def observe(self, index, targets, input_size):
        self.batches += 1
        ids = [int(t['image_id'].item()) for t in targets]
        self.image_ids.extend(ids)
        if self.model.current_front is None or self.model.current_common is None:
            self.errors.append(f'batch {index}: missing frontend output')
            return
        if self.alpha == 0.:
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
                self.errors.append(f'batch {index}: no alpha0 reference')
                return
            baseline = self.baseline[index]
            if ids != baseline['ids'] or input_size != baseline['input_size']:
                self.errors.append(f'batch {index}: image order or input size changed')
                return
            for key in self.mismatches:
                self.mismatches[key] += int(not torch.equal(
                    self.model.current_front[key], baseline['front'][key]))
        for i, target in enumerate(targets):
            self.records.append(image_geometry_record(
                ids[i], target, input_size, baseline['common']['pred_boxes'][i],
                baseline['boxes'][i], self.model.current_boxes[i], baseline['indices'][i]))

    def audit_result(self):
        expected_calls = len(self.loader) if self.alpha == 0. else 0
        passed = (not self.errors and not any(self.mismatches.values())
                  and self.batches == len(self.loader) == len(self.baseline)
                  and self.matcher_calls == expected_calls)
        return dict(passed=passed, alpha=self.alpha, batches=self.batches,
                    baseline_batches=len(self.baseline), matcher_calls=self.matcher_calls,
                    total_matcher_calls=self.total_matcher_calls,
                    mismatched_batches=dict(self.mismatches), errors=list(self.errors))


def metric_delta(after, before):
    delta = [100 * (a - b) for a, b in zip(metric_vector(after), metric_vector(before))]
    return dict(zip(('AP', 'AP50', 'AP75', 'APs'), delta[:4]), all_12=delta)


def run(args, report):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate

    expected_zero = None
    if args.reference_ablation:
        reference = json.loads(Path(args.reference_ablation).read_text())
        if (reference.get('passed') is not True or
                Path(reference['checkpoint']).resolve() != Path(args.checkpoint).resolve()):
            raise ValueError('Reference ablation must pass and use the same checkpoint')
        expected_zero = metric_vector(reference['disabled_metrics'])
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
    model = ScaleCaptureModel(detector).to(device).eval().requires_grad_(False)
    criterion = cfg.criterion.to(device).eval()
    postprocessor = cfg.postprocessor.to(device)
    original_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    if len(original_loader.dataset) != 548:
        raise ValueError('Expected all 548 validation images')
    loader = GeometryLoader(original_loader, model, criterion.matcher, device)
    evaluator = cfg.evaluator
    report.update(checkpoint_load=loaded, alphas=list(ALPHAS), world_size=8,
                  precision='FP32', validation_batch_size=32, metric_tolerance=METRIC_TOLERANCE,
                  assignment='One alpha0 coarse-query Hungarian match per batch; reused for every alpha',
                  geometry_reference_alpha=0., inference_uses_gt=False, results={})
    try:
        for alpha in ALPHAS:
            key = str(alpha)
            loader.begin(alpha)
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
            item = dict(metrics=metrics, checks=checks, unique_images=len(unique),
                        evaluated_samples=samples, padding_samples_removed=samples-len(unique),
                        rank_audits=[{k: v for k, v in x.items() if k not in ('records', 'image_ids')}
                                     for x in gathered])
            expected = metric_vector(loaded['expected_metrics']) if alpha == 1. else expected_zero if alpha == 0. else None
            if expected is not None:
                deviations = [abs(a-b) for a, b in zip(values, expected)]
                matches = all(dist_utils.all_gather(max(deviations) <= METRIC_TOLERANCE))
                item['metric_reproduction'] = dict(passed=matches, deviations=deviations,
                                                   source='checkpoint' if alpha == 1 else 'reference_ablation')
                checks['baseline_metrics_match'] = matches
            report['results'][key] = item
            if not all(checks.values()):
                raise RuntimeError(f'alpha={alpha}: metrics, assignment or complete-dataset check failed')
            if dist_utils.is_main_process():
                ordered = [unique[i] for i in sorted(unique)]
                item['geometry'] = summarize_geometry(ordered)
                pairs = Path(args.output).with_name(f'{Path(args.output).stem}.alpha{key}.pairs.json.gz')
                pairs.parent.mkdir(parents=True, exist_ok=True)
                with gzip.open(pairs, 'wt', encoding='utf-8') as stream:
                    json.dump(ordered, stream, allow_nan=False, separators=(',', ':'))
                item['fixed_pair_records'] = str(pairs.resolve())
            if dist_utils.is_main_process():
                print(json.dumps(dict(alpha=alpha, metrics=metrics, checks=checks)), flush=True)
        for key, item in report['results'].items():
            item['relative_to_alpha0'] = metric_delta(item['metrics'], report['results']['0.0']['metrics'])
            item['relative_to_alpha1'] = metric_delta(item['metrics'], report['results']['1.0']['metrics'])
        report.update(passed=True, delta_units='percentage points for AP metrics; raw IoU and original '
                      'pixels for geometry', model_parameter_updates=0,
                      interpretation='Inference strength scan on fixed weights; geometry uses alpha0 '
                      'predictions and the same coarse-query assignment as reference')
    finally:
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--reference-ablation')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = dict(passed=False, checkpoint=str(Path(args.checkpoint).resolve()), seed=args.seed,
                  config=str(Path(args.config).resolve()),
                  reference_ablation=str(Path(args.reference_ablation).resolve()) if args.reference_ablation else None)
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
