#!/usr/bin/env python3
"""Evaluate trained EMA or raw weights with content on/off and fixed selection."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
METRIC_TOLERANCE = 1e-5


@contextmanager
def disabled_branch(model, target):
    """Temporarily remove the selected contribution without editing any weights."""
    frontend = model.frontend
    intervention = dict(projection_calls=0)
    if target == 'content':
        enabled = frontend.content_enabled
        frontend.content_enabled = False
        try:
            yield intervention
        finally:
            frontend.content_enabled = enabled
    elif target == 'spatial':
        projection = getattr(frontend.content_head, 'spatial_projection', None)
        if (getattr(frontend, 'content_spatial_mode', None) != 'centered'
                or projection is None or not frontend.content_enabled):
            raise ValueError('Ws ablation requires centered spatial evidence and enabled original content')

        def zero_output(_module, _inputs, output):
            intervention['projection_calls'] += 1
            return torch.zeros_like(output)

        handle = projection.register_forward_hook(zero_output)
        try:
            yield intervention
        finally:
            handle.remove()
    else:
        raise ValueError('Ablation target must be content or spatial')


def metric_vector(metrics):
    values = metrics.get('coco_eval_bbox', [])
    if len(values) != 12 or not all(math.isfinite(value) for value in values):
        raise ValueError('Expected all twelve finite COCO bbox metrics')
    return values


def load_trained_ema(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if (not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('ema'), dict)
            or not isinstance(checkpoint['ema'].get('module'), dict)):
        raise ValueError('Ablation requires the complete trained ema.module')
    model.load_state_dict(checkpoint['ema']['module'], strict=True)
    expected = checkpoint.get('metrics', {})
    metric_vector(expected)
    return dict(epoch=checkpoint.get('epoch', checkpoint.get('last_epoch')),
                expected_metrics=expected, component='ema.module', strict_load=True,
                state_tensors=len(checkpoint['ema']['module']))


def load_component(model, checkpoint_path, component='ema'):
    """Saved validation metrics belong to EMA, never to the raw model state."""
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


def enabled_metric_report(enabled, loaded):
    values = metric_vector(enabled)
    if not loaded['reproduction_required']:
        return dict(enabled_metric_deviations=None, enabled_matches_checkpoint=None)
    expected = metric_vector(loaded['expected_metrics'])
    deviations = [abs(left - right) for left, right in zip(values, expected)]
    return dict(enabled_metric_deviations=deviations,
                enabled_matches_checkpoint=max(deviations) <= METRIC_TOLERANCE)


class SelectionAudit:
    """Record CPU evidence on the first pass; defer hook errors until all ranks finish."""
    def __init__(self):
        self.reference = []
        self.disabled = False
        self.comparison_batches = 0
        self.errors = []
        self.mismatches = dict(selected_indices=0, boxes_unact=0, enc_logits=0)

    def begin_disabled(self):
        self.disabled = True

    def __call__(self, _module, _inputs, output):
        index = self.comparison_batches if self.disabled else len(self.reference)
        if self.disabled:
            self.comparison_batches += 1
        try:
            pool = output['pool']
            current = dict(selected_indices=pool['ids'].gather(1, pool['selected_local']),
                           boxes_unact=output['boxes_unact'], enc_logits=output['enc_logits'])
            current = {key: value.detach().cpu().clone() for key, value in current.items()}
            if not self.disabled:
                self.reference.append(current)
            elif index >= len(self.reference) or self.reference[index] is None:
                self.errors.append(f'No enabled reference for batch {index}')
            else:
                for key, value in current.items():
                    self.mismatches[key] += int(not torch.equal(value, self.reference[index][key]))
        except Exception as error:
            self.errors.append(f'batch {index}: {type(error).__name__}: {error}')
            if not self.disabled:
                self.reference.append(None)

    def result(self):
        same_count = len(self.reference) == self.comparison_batches and bool(self.reference)
        return dict(passed=same_count and not self.errors and not any(self.mismatches.values()),
                    enabled_batches=len(self.reference), disabled_batches=self.comparison_batches,
                    mismatched_batches=dict(self.mismatches), errors=list(self.errors))


class ImageIdLoader:
    """Keep the original validation loader and record its exact image order."""
    def __init__(self, loader):
        self.loader = loader
        self.sampler = loader.sampler
        self.image_ids = []

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        self.image_ids = []
        for samples, targets in self.loader:
            self.image_ids.extend(int(target['image_id'].item()) for target in targets)
            yield samples, targets


def make_attention_diagnostics(model, loader, target):
    from tools.probe_query_attention import ContentDiagnostics

    frontend = model.frontend
    if (target != 'content' or not getattr(frontend, 'content_attention', False)
            or getattr(frontend, 'content_attention_value_source', None) != 'feature'):
        raise ValueError('Attention diagnostics require feature-V attention and full content ON/OFF')
    return ContentDiagnostics(loader)


def summarize_attention_diagnostics(rank_reports, expected_unique=548):
    from tools.probe_query_attention import summarize_content_records

    if any(item['errors'] or len(item['records']) != item['expected_images'] for item in rank_reports):
        raise RuntimeError('Attention diagnostic hooks failed or missed validation images')
    summary = summarize_content_records([item['records'] for item in rank_reports])
    if summary['unique_images'] != expected_unique:
        raise RuntimeError('Attention diagnostics do not cover the complete validation set')
    return summary


def run(args, report):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate

    target = getattr(args, 'ablation_target', 'content')
    component = getattr(args, 'component', 'ema')
    weight_label = 'EMA' if component == 'ema' else 'raw model'
    report.update(ablation_target=target, component=component, interpretation=(
        f'Fixed trained {weight_label}; only inference-time Ws output is zeroed; original content head stays enabled'
        if target == 'spatial' else
        f'Fixed trained {weight_label}; only inference-time content residual is disabled'))
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Ablation must reproduce the original eight-GPU validation layout')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg = YAMLConfig(args.config)
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    if cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0:
        raise ValueError('DDF must remain disabled')
    if cfg.yaml_cfg['val_dataloader']['total_batch_size'] != 32:
        raise ValueError('Expected original total validation batch size 32')
    model = cfg.model
    loaded = load_component(model, args.checkpoint, component)
    if model.frontend.content_head is None or model.frontend.num_queries != 300:
        raise ValueError('Expected a trained content head and 300 decoder queries')
    model.to(device).eval().requires_grad_(False)
    criterion = cfg.criterion.to(device).eval()
    postprocessor = cfg.postprocessor.to(device)
    loader = ImageIdLoader(dist_utils.warp_loader(cfg.val_dataloader, shuffle=False))
    if len(loader.loader.dataset) != 548:
        raise ValueError('Expected the complete 548-image validation set')
    evaluator = cfg.evaluator
    audit = SelectionAudit()
    handle = model.frontend.register_forward_hook(audit)
    diagnostics = None
    diagnostic_handle = None
    if getattr(args, 'attention_diagnostics', False):
        diagnostics = make_attention_diagnostics(model, loader, target)
        diagnostic_handle = model.frontend.register_forward_hook(diagnostics)
    if getattr(model.frontend, 'content_attention', False):
        report.update(attention_value_source=model.frontend.content_attention_value_source)
        if target == 'content':
            report['interpretation'] = (f'Fixed trained {weight_label}; inference-time attention reconstruction ON/OFF; '
                                        'OFF restores the original encoder query content, not a residual ablation')
    report.update(checkpoint_load=loaded, world_size=8, total_batch_size=32,
                  precision='FP32', dataset_images=548, metric_tolerance=METRIC_TOLERANCE)
    try:
        model.frontend.content_enabled = True
        if diagnostics is not None:
            diagnostics.enabled = True
        enabled, _ = evaluate(model, criterion, postprocessor, loader, evaluator, device,
                              epoch=loaded['epoch'], use_wandb=False)
        enabled_ids = list(loader.image_ids)
        report.update(enabled_metrics=enabled, **enabled_metric_report(enabled, loaded))
        if loaded['reproduction_required']:
            match_by_rank = dist_utils.all_gather(report['enabled_matches_checkpoint'])
            report['enabled_matches_checkpoint'] = all(match_by_rank)
            if not all(match_by_rank):
                raise RuntimeError('Enabled EMA did not reproduce the saved twelve metrics')

        audit.begin_disabled()
        if diagnostics is not None:
            diagnostics.enabled = False
        with disabled_branch(model, target) as intervention:
            disabled, _ = evaluate(model, criterion, postprocessor, loader, evaluator, device,
                                   epoch=loaded['epoch'], use_wandb=False)
            original_content_preserved = bool(model.frontend.content_enabled)
        differences = [100 * (left - right) for left, right in
                       zip(metric_vector(enabled), metric_vector(disabled))]
        rank_report = audit.result()
        rank_report.update(rank=dist_utils.get_rank(), image_ids=enabled_ids,
                           evaluated_samples=len(enabled_ids),
                           image_order_equal=enabled_ids == loader.image_ids)
        if target == 'spatial':
            rank_report.update(ws_projection_calls=intervention['projection_calls'],
                               original_content_preserved=original_content_preserved)
            rank_report['passed'] = (rank_report['passed'] and original_content_preserved
                and intervention['projection_calls'] == rank_report['disabled_batches']
                and intervention['projection_calls'] > 0)
        rank_reports = dist_utils.all_gather(rank_report)
        image_ids = [image_id for result in rank_reports for image_id in result['image_ids']]
        all_equal = {key: all(result['mismatched_batches'][key] == 0 for result in rank_reports)
                     for key in audit.mismatches}
        passed = (all(result['passed'] and result['image_order_equal'] for result in rank_reports)
                  and len(set(image_ids)) == 548)
        report.update(disabled_metrics=disabled, enabled_minus_disabled=dict(
                          zip(('AP', 'AP50', 'AP75', 'APs'), differences[:4]), all_12=differences),
                      delta_units='percentage points', all_selected_indices_equal=all_equal['selected_indices'],
                      all_reference_boxes_equal=all_equal['boxes_unact'],
                      all_candidate_logits_equal=all_equal['enc_logits'],
                      evaluated_samples=len(image_ids), unique_images=len(set(image_ids)),
                      padding_samples=len(image_ids) - len(set(image_ids)),
                      sampling_note='DistributedSampler may pad repeated images; COCO merges by image ID',
                      rank_audits=[{key: value for key, value in result.items() if key != 'image_ids'}
                                   for result in rank_reports], passed=passed)
        if target == 'spatial':
            report.update(original_content_preserved=all(
                result['original_content_preserved'] for result in rank_reports),
                ws_projection_calls_by_rank=[result['ws_projection_calls'] for result in rank_reports],
                intervention='Zero only spatial_projection forward output via a temporary hook; weights unchanged')
        if not passed:
            raise RuntimeError('Selection, reference, score or validation-image audit failed')
        if diagnostics is not None:
            diagnostic_reports = dist_utils.all_gather(dict(
                records=diagnostics.records, errors=diagnostics.errors, expected_images=len(enabled_ids)))
            report['content_statistics'] = summarize_attention_diagnostics(diagnostic_reports)
            report['attention_diagnostic_pass'] = 'ON only; unique-image statistics with padding removed'
    finally:
        handle.remove()
        if diagnostic_handle is not None:
            diagnostic_handle.remove()
        model.frontend.content_enabled = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--component', choices=('ema', 'model'), default='ema',
                        help='Load EMA (saved-metric reproduction required) or raw model weights')
    parser.add_argument('--output', required=True)
    parser.add_argument('--ablation-target', choices=('content', 'spatial'), default='content',
                        help='disable the complete content residual or only the new Ws projection output')
    parser.add_argument('--attention-diagnostics', action='store_true',
                        help='Record trained feature-V attention and query statistics during the ON pass')
    args = parser.parse_args()
    report = dict(passed=False, checkpoint=str(Path(args.checkpoint).resolve()),
                  config=str(Path(args.config).resolve()), component=args.component, seed=0)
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
            # Avoid the archive's atexit cleanup barrier when a rank has failed.
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
