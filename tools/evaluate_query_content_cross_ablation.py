#!/usr/bin/env python3
"""Cross final boxes and class logits before postprocessing at fixed query slots."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_query_content_ablation import (
    ImageIdLoader, METRIC_TOLERANCE, SelectionAudit, load_trained_ema, metric_vector,
)

MODES = ('on_on', 'off_off', 'on_boxes_off_scores', 'off_boxes_on_scores')


def mix_outputs(enabled, disabled, mode):
    if mode not in MODES:
        raise ValueError(f'Unknown cross-ablation mode: {mode}')
    boxes = enabled if mode in ('on_on', 'on_boxes_off_scores') else disabled
    scores = enabled if mode in ('on_on', 'off_boxes_on_scores') else disabled
    # Raw tensors share decoder-slot order; postprocessing does its own TopK later.
    return dict(pred_boxes=boxes['pred_boxes'], pred_logits=scores['pred_logits'])


class CrossContentModel(nn.Module):
    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.set_mode('on_on')

    def set_mode(self, mode):
        if mode not in MODES:
            raise ValueError(f'Unknown cross-ablation mode: {mode}')
        self.mode = mode
        self.paired_batches = 0
        self.errors = []
        self.mismatches = dict(selected_indices=0, boxes_unact=0, enc_logits=0)

    def audit_result(self):
        return dict(passed=not self.errors and not any(self.mismatches.values()),
                    paired_batches=self.paired_batches, errors=list(self.errors),
                    mismatched_batches=dict(self.mismatches))

    def forward(self, samples):
        previous = self.detector.frontend.content_enabled
        handle = None
        try:
            if self.mode in ('on_on', 'off_off'):
                self.detector.frontend.content_enabled = self.mode == 'on_on'
                return self.detector(samples)
            audit = SelectionAudit()
            handle = self.detector.frontend.register_forward_hook(audit)
            self.detector.frontend.content_enabled = True
            enabled = self.detector(samples)
            audit.begin_disabled()
            self.detector.frontend.content_enabled = False
            disabled = self.detector(samples)
            result = audit.result()
            self.paired_batches += 1
            for key, count in result['mismatched_batches'].items():
                self.mismatches[key] += count
            self.errors.extend(result['errors'])
            if result['enabled_batches'] != 1 or result['disabled_batches'] != 1:
                self.errors.append('Expected one frontend call per content state')
            return mix_outputs(enabled, disabled, self.mode)
        finally:
            if handle is not None:
                handle.remove()
            self.detector.frontend.content_enabled = previous


def run(args, report):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate

    reference = json.loads(Path(args.reference_ablation).read_text())
    if reference.get('passed') is not True:
        raise ValueError('The reference on/off ablation did not pass')
    if Path(reference['checkpoint']).resolve() != Path(args.checkpoint).resolve():
        raise ValueError('Reference ablation and cross ablation must use the same checkpoint')
    expected_off = metric_vector(reference['disabled_metrics'])
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected the original eight-GPU validation layout')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg = YAMLConfig(args.config)
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    if cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0:
        raise ValueError('DDF must remain disabled')
    if cfg.yaml_cfg['val_dataloader']['total_batch_size'] != 32:
        raise ValueError('Expected total validation batch size 32')
    detector = cfg.model
    loaded = load_trained_ema(detector, args.checkpoint)
    if detector.frontend.content_head is None or detector.frontend.num_queries != 300:
        raise ValueError('Expected a trained content head and 300 decoder queries')
    model = CrossContentModel(detector).to(device).eval().requires_grad_(False)
    criterion = cfg.criterion.to(device).eval()
    postprocessor = cfg.postprocessor.to(device)
    loader = ImageIdLoader(dist_utils.warp_loader(cfg.val_dataloader, shuffle=False))
    if len(loader.loader.dataset) != 548:
        raise ValueError('Expected all 548 validation images')
    evaluator = cfg.evaluator
    report.update(checkpoint_load=loaded, world_size=8, precision='FP32', total_batch_size=32,
                  metric_tolerance=METRIC_TOLERANCE, metrics={}, baseline_checks={}, audits={})
    original_ids = None
    for mode in MODES:
        model.set_mode(mode)
        metrics, _ = evaluate(model, criterion, postprocessor, loader, evaluator, device,
                              epoch=loaded['epoch'], use_wandb=False)
        values = metric_vector(metrics)
        if original_ids is None:
            original_ids = list(loader.image_ids)
        local = dict(rank=dist_utils.get_rank(), image_ids=list(loader.image_ids),
                     image_order_equal=original_ids == loader.image_ids,
                     expected_batches=len(loader), **model.audit_result())
        audits = dist_utils.all_gather(local)
        image_ids = [image_id for item in audits for image_id in item['image_ids']]
        unique_images = len(set(image_ids))
        mode_passed = all(item['passed'] and item['image_order_equal'] for item in audits)
        if mode not in ('on_on', 'off_off'):
            mode_passed = mode_passed and all(item['paired_batches'] == item['expected_batches']
                                               for item in audits)
        mode_passed = mode_passed and unique_images == 548
        report['metrics'][mode] = metrics
        report['audits'][mode] = dict(passed=mode_passed, unique_images=unique_images,
            evaluated_samples=len(image_ids), padding_samples=len(image_ids) - unique_images,
            all_selected_indices_equal=all(item['mismatched_batches']['selected_indices'] == 0 for item in audits),
            all_reference_boxes_equal=all(item['mismatched_batches']['boxes_unact'] == 0 for item in audits),
            all_candidate_logits_equal=all(item['mismatched_batches']['enc_logits'] == 0 for item in audits),
            rank_audits=[{key: value for key, value in item.items() if key != 'image_ids'} for item in audits])
        if mode in ('on_on', 'off_off'):
            expected = metric_vector(loaded['expected_metrics']) if mode == 'on_on' else expected_off
            deviations = [abs(a - b) for a, b in zip(values, expected)]
            matches = all(dist_utils.all_gather(max(deviations) <= METRIC_TOLERANCE))
            report['baseline_checks'][mode] = dict(matches=matches, deviations=deviations)
            mode_passed = mode_passed and matches
        if not mode_passed:
            raise RuntimeError(f'{mode}: baseline reproduction or fixed-selection audit failed')
    off = metric_vector(report['metrics']['off_off'])
    report['relative_to_off_off'] = {}
    for mode, metrics in report['metrics'].items():
        delta = [100 * (a - b) for a, b in zip(metric_vector(metrics), off)]
        report['relative_to_off_off'][mode] = dict(zip(('AP', 'AP50', 'AP75', 'APs'), delta[:4]),
                                                   all_12=delta)
    report.update(passed=True, delta_units='percentage points',
                  query_slot_order='raw decoder output order; mixing precedes the original postprocessor TopK',
                  interaction_note='Boxes and scores are coupled; cross-combination differences are diagnostic '
                                   'and cannot be added or interpreted as contribution percentages')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--reference-ablation', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = dict(passed=False, checkpoint=str(Path(args.checkpoint).resolve()),
                  config=str(Path(args.config).resolve()),
                  reference_ablation=str(Path(args.reference_ablation).resolve()),
                  groups=list(MODES), seed=0,
                  interpretation='Fixed trained EMA; cross raw final boxes and logits from content on/off')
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
            print(json.dumps(report, allow_nan=False), flush=True)
        if failed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
