#!/usr/bin/env python3
"""Half only the final-raw tangent logits; evaluate half AP and fixed-pair geometry."""
import argparse
from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.diagnose_tangent_sampling import (
    load_final_raw, observe_model, paired_batch, summarize_matched_sampling,
)
from tools.evaluate_boundary_first_sampling import DiagnosticLoader, STAGES, summarize_sampling
from tools.evaluate_query_condition_sampling import metric_difference
from tools.evaluate_query_content_ablation import metric_vector
from tools.query_content_geometry import summarize_geometry


@contextmanager
def tangent_half(model):
    """Install before observer hooks so their logits are the actual scaled values."""
    head = model.first_sampling_head
    if head.tangent_projection is None:
        raise ValueError('Half intervention requires the existing tangent projection')
    handle = head.tangent_projection.register_forward_hook(lambda _m, _inputs, output: output * .5)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def observe_half_coco(model, loader, postprocessor, evaluator):
    """Reuse the half inference output; OFF contributes no COCO predictions."""
    counts = dict(batches=0, images=0)
    def update(_module, _inputs, output):
        if not model.first_sampling_head.tangent_enabled:
            return
        sizes = torch.stack([target['orig_size'] for target in loader.targets]).to(output['pred_boxes'].device)
        results = postprocessor(output, sizes)
        evaluator.update({target['image_id'].item(): result for target, result in zip(loader.targets, results)})
        counts['batches'] += 1
        counts['images'] += len(results)
    handle = model.register_forward_hook(update)
    try:
        yield counts
    finally:
        handle.remove()


def check_reference_record(current, reference):
    """An unchanged OFF model must preserve the exact prior assignment and geometry."""
    if current['image_id'] != reference['image_id'] or current['predicted_small'] != reference['predicted_small']:
        raise ValueError('Reference image or predicted-small identity changed')
    keys = ('total_gt', 'gt_size_counts', 'query_indices', 'gt_indices', 'matched_gt_area',
            'coarse_iou', 'off_iou', 'off_edge_abs_px')
    for stage in STAGES:
        for key in keys:
            if current['stages'][stage][key] != reference['stages'][stage][key]:
                raise ValueError(f'Reference {stage}.{key} is not exact')
    return True


def canonical_reference_records(gathered, references):
    """Use the same rank-order first occurrence as the saved 548-image reference.

    DistributedSampler pads 548 images to 552; a repeated image can have a
    different batch size and numerical ordering. Its discarded occurrence must
    not be compared with the retained reference. Batch-local ON/OFF protections
    still apply to every occurrence before gathering.
    """
    unique, observed = {}, 0
    for item in gathered:
        for record in item['records']:
            observed += 1
            unique.setdefault(record['image_id'], record)
    ordered = [unique[key] for key in sorted(unique)]
    for record in ordered:
        image_id = record['image_id']
        if image_id not in references:
            raise ValueError(f'Canonical image {image_id} is absent from the reference')
        try:
            check_reference_record(record, references[image_id])
        except ValueError as error:
            raise ValueError(f'Canonical image {image_id}: {error}') from error
    return ordered, observed


def load_reference(path, checkpoint_path, loaded):
    reference = json.loads(Path(path).read_text())
    source = reference.get('checkpoint_load', {})
    if (reference.get('passed') is not True or reference.get('unique_images') != 548
            or Path(reference.get('checkpoint', '')).resolve() != Path(checkpoint_path).resolve()
            or source.get('component') != 'model' or source.get('epoch') != 39
            or source.get('completed_epochs') != 40 or source.get('source_epoch') != 83
            or reference.get('precision') != 'FP32' or reference.get('total_batch_size') != 32
            or not reference.get('original_first_sampling_always_enabled')):
        raise ValueError('Expected passed source-matched final-raw full/OFF diagnostic')
    for key in ('referenced_on_metrics', 'referenced_off_metrics'):
        if metric_vector(source[key]) != metric_vector(loaded[key]):
            raise ValueError('Reference metrics do not match the final raw training record')
    with gzip.open(reference['fixed_pair_records'], 'rt', encoding='utf-8') as stream:
        records = json.load(stream)
    indexed = {record['image_id']: record for record in records}
    if len(indexed) != len(records) or len(indexed) != 548:
        raise ValueError('Expected exactly 548 unique reference pair records')
    return reference, indexed


def geometry_half_minus_full(records, references):
    summaries = {}
    for stage in STAGES:
        changed = []
        for record in records:
            full = references[record['image_id']]['stages'][stage]
            half = dict(record['stages'][stage])
            half.update(off_iou=full['on_iou'], off_edge_abs_px=full['on_edge_abs_px'])
            changed.append(half)
        summaries[stage] = summarize_geometry(changed)
    return summaries


@torch.no_grad()
def run(args, report):
    from src.core import YAMLConfig
    from src.misc import dist_utils

    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected eight GPU processes')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg = YAMLConfig(args.config)
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    if (cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0
            or cfg.yaml_cfg['val_dataloader']['total_batch_size'] != 32):
        raise ValueError('Expected DDF off and validation batch32')
    model = cfg.model
    loaded = load_final_raw(model, args.checkpoint, args.training_metrics)
    reference, reference_pairs = load_reference(args.reference_diagnostic, args.checkpoint, loaded)
    head = model.first_sampling_head
    if (head is None or not model.first_sampling_enabled or head.max_pixels != 2.
            or head.query_projection is not None or head.tangent_projection is None
            or tuple(head.tangent_projection.weight.shape) != (48, 1152)
            or model.second_sampling_head is not None or model.first_weight_head is not None
            or model.frontend.num_queries != 300 or model.frontend.content_head is not None
            or getattr(model, 'requires_gt', False)):
        raise ValueError('Expected original C/first sampling/G5 plus only the tangent projection')
    model.float().to(device).eval().requires_grad_(False)
    matcher = cfg.criterion.to(device).eval().matcher
    loader = DiagnosticLoader(dist_utils.warp_loader(cfg.val_dataloader, shuffle=False))
    if len(loader.loader.dataset) != 548:
        raise ValueError('Expected the complete 548-image validation set')
    postprocessor = cfg.postprocessor.to(device).eval()
    evaluator = cfg.evaluator
    evaluator.cleanup()
    records, batch_checks = [], []
    with tangent_half(model), observe_model(model, loader, matcher) as capture, \
            observe_half_coco(model, loader, postprocessor, evaluator) as coco_counts:
        for index, (samples, targets) in enumerate(loader):
            current, checks = paired_batch(model, capture, samples.to(device), targets)
            records.extend(current)
            batch_checks.append(checks)
            if index % 5 == 0:
                print(json.dumps(dict(batch=index+1, batches=len(loader), half_and_off_images=len(records))), flush=True)
        local = dict(records=records, batches=len(batch_checks), matcher_calls=capture.matcher_calls,
            input_invariants={key: all(item[key] for item in batch_checks) for key in batch_checks[0]},
            half_coco_counts=dict(coco_counts),
            rank=dist_utils.get_rank(), passed=bool(batch_checks)
                and len(batch_checks)==capture.matcher_calls==coco_counts['batches']
                and len(records)==coco_counts['images'])
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    evaluator.summarize()
    half_metrics = dict(coco_eval_bbox=evaluator.coco_eval['bbox'].stats.tolist())
    metric_vector(half_metrics)
    gathered = dist_utils.all_gather(local)
    ordered, observed = canonical_reference_records(gathered, reference_pairs)
    checks = dict(all_rank_audits_passed=all(item['passed'] and all(item['input_invariants'].values()) for item in gathered),
        full_validation_images=len(ordered)==548,
        expected_gt_count=sum(record['stages']['final']['total_gt'] for record in ordered)==38759,
        matches_reference_image_ids={record['image_id'] for record in ordered}==set(reference_pairs),
        reference_pairs_and_off_geometry_exact=True)
    report.update(checkpoint_load=loaded, checks=checks, half_metrics=half_metrics,
        referenced_full_metrics=loaded['referenced_on_metrics'], referenced_off_metrics=loaded['referenced_off_metrics'],
        half_minus_off=metric_difference(half_metrics, loaded['referenced_off_metrics']),
        half_minus_full=metric_difference(half_metrics, loaded['referenced_on_metrics']),
        metric_units='percentage points', metrics_recomputed=dict(half=True, full=False, off=False),
        world_size=8, precision='FP32', total_batch_size=32, unique_images=len(ordered),
        evaluated_samples=observed, padding_samples_removed=observed-len(ordered),
        rank_audits=[{key:value for key,value in item.items() if key!='records'} for item in gathered],
        reference_pair_check_tolerance=0., reference_pair_check_stage='after_rank_order_deduplication',
        inference_uses_gt=False,
        original_first_sampling_always_enabled=True, tangent_scale=.5,
        intervention='2*tanh(original_logits + 0.5*tangent_logits); original projection and ±2 pixel bound preserved',
        assignment='One C coarse assignment per batch, exact reference match; same query/GT for half/OFF/full and three stages',
        saturation_definition=reference['saturation_definition'], derivative_definition=reference['derivative_definition'],
        geometry_units=reference['geometry_units'], stage_definitions=reference['stage_definitions'])
    if not all(checks.values()):
        raise ValueError('Half inference or reference-pair audit failed')
    if dist_utils.is_main_process():
        report['geometry_half_minus_off'] = {stage:summarize_geometry([record['stages'][stage] for record in ordered]) for stage in STAGES}
        report['geometry_half_minus_full'] = geometry_half_minus_full(ordered, reference_pairs)
        report['referenced_geometry_full_minus_off'] = reference['geometry']
        report['sampling'] = summarize_sampling(ordered)
        report['matched_gt_sampling'] = summarize_matched_sampling(ordered)
        pairs = Path(args.output).with_suffix('.pairs.json.gz')
        pairs.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(pairs, 'wt', encoding='utf-8') as stream:
            json.dump(ordered, stream, allow_nan=False, separators=(',', ':'))
        report['fixed_pair_records'] = str(pairs.resolve())
    report['passed'] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'training-metrics', 'reference-diagnostic', 'output'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    report = dict(passed=False, checkpoint=str(Path(args.checkpoint).resolve()),
        config=str(Path(args.config).resolve()), reference_diagnostic=str(Path(args.reference_diagnostic).resolve()),
        seed=0, tangent_scale=.5,
        interpretation='Only final raw tangent Ws output is halved before tanh; full/OFF AP are referenced, not reevaluated')
    try:
        run(args, report)
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if int(os.environ.get('RANK', 0)) == 0:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
            print(json.dumps(dict(passed=report['passed'], output=str(path), error=report.get('error'))), flush=True)
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
