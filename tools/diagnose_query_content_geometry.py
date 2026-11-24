#!/usr/bin/env python3
"""Compare final geometry using one common coarse-query Hungarian assignment."""
import argparse
from contextlib import nullcontext
import gzip
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_query_content_ablation import SelectionAudit, disabled_branch, load_trained_ema
from tools.query_content_geometry import (
    image_geometry_record, normalized_target, selected_predictions, summarize_geometry,
)


@torch.no_grad()
def run_pair(model, samples, ablation_target='content', decompose=False):
    """Compare one identical input; the common coarse assignment stays external."""
    if decompose and ablation_target != 'spatial':
        raise ValueError('Stage decomposition requires Ws-only ablation')
    probe = None
    if ablation_target == 'spatial':
        from tools.query_spatial_amplitude import SpatialAmplitudeCapture
        probe = SpatialAmplitudeCapture(model.frontend.content_head, decompose=decompose)
    audit, common = SelectionAudit(), {}

    def capture(module, inputs, output):
        audit(module, inputs, output)
        if not audit.disabled:
            common.update(selected_predictions(output))

    previous = model.frontend.content_enabled
    handle = model.frontend.register_forward_hook(capture)
    try:
        model.frontend.content_enabled = True
        with probe if probe is not None else nullcontext():
            enabled = model(samples)
            audit.begin_disabled()
            if probe is not None:
                probe.begin_off()
            with disabled_branch(model, ablation_target) as intervention:
                disabled = model(samples)
                content_preserved = bool(model.frontend.content_enabled)
            amplitude = probe.result() if probe is not None else None
    finally:
        handle.remove()
        model.frontend.content_enabled = previous
    result = audit.result()
    result['passed'] = (result['passed'] and result['enabled_batches'] == 1
                        and result['disabled_batches'] == 1)
    if ablation_target == 'spatial':
        result.update(original_content_preserved=content_preserved,
                      ws_projection_calls=intervention['projection_calls'])
        result['passed'] = (result['passed'] and content_preserved
                            and intervention['projection_calls'] == 1)
    return enabled, disabled, common, result, amplitude


@torch.no_grad()
def run(args, report):
    from src.core import YAMLConfig
    from src.misc import dist_utils

    ablation_target = getattr(args, 'ablation_target', 'content')
    decompose = getattr(args, 'decompose_spatial', False)
    if decompose and ablation_target != 'spatial':
        raise ValueError('Stage decomposition requires Ws-only ablation')
    reference = json.loads(Path(args.reference_cross).read_text())
    if reference.get('passed') is not True:
        raise ValueError('The reference ablation must have passed')
    if Path(reference['checkpoint']).resolve() != Path(args.checkpoint).resolve():
        raise ValueError('Geometry and reference ablation must use the same checkpoint')
    if ablation_target == 'spatial' and (reference.get('ablation_target') != 'spatial'
            or reference.get('original_content_preserved') is not True):
        raise ValueError('Ws geometry requires the verified Ws-only reference ablation')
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
    loaded = load_trained_ema(model, args.checkpoint)
    if ablation_target == 'spatial' and loaded['expected_metrics'] != reference['enabled_metrics']:
        raise ValueError('Checkpoint metrics differ from the verified reference ON metrics')
    if model.frontend.content_head is None or model.frontend.num_queries != 300:
        raise ValueError('Expected the trained content head and 300 decoder queries')
    model.to(device).eval().requires_grad_(False)
    matcher = cfg.criterion.matcher.to(device).eval()
    loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    if len(loader.dataset) != 548:
        raise ValueError('Expected the full 548-image validation set')
    report.update(checkpoint_load=loaded, world_size=8, precision='FP32',
                  ablation_target=ablation_target,
                  spatial_stage_decomposition=decompose,
                  validation_batch_size=32,
                  matcher=dict(cost_class=matcher.cost_class, cost_bbox=matcher.cost_bbox,
                               cost_giou=matcher.cost_giou, use_focal_loss=matcher.use_focal_loss,
                               alpha=matcher.alpha, gamma=matcher.gamma),
                  assignment='One Hungarian match from common selected coarse boxes and logits; '
                             'the same query/GT indices are used for both final outputs',
                  coordinate_system='GT loader boxes are resized-image pixel XYXY; orig_size is [W,H]; '
                                    'errors are in original-image pixels; predictions are not clipped',
                  gt_area_source='Original annotation target.area; small<1024, medium[1024,9216), large>=9216',
                  inference_uses_gt=False)
    records, batch_audits = [], []
    matcher_calls = 0
    for batch_index, (samples, targets) in enumerate(loader):
        samples = samples.to(device)
        input_size = tuple(samples.shape[-2:])
        if input_size != (640, 640):
            raise ValueError('Expected validation size 640x640')
        enabled, disabled, common, result, amplitude = run_pair(
            model, samples, ablation_target, decompose=decompose)
        batch_audits.append(result)
        match_targets = [{key: value.to(device) for key, value in normalized_target(t, input_size).items()}
                         for t in targets]
        indices = matcher(common, match_targets)['indices']
        matcher_calls += 1
        for i, target in enumerate(targets):
            record = image_geometry_record(
                int(target['image_id'].item()), target, input_size,
                common['pred_boxes'][i].cpu(), disabled['pred_boxes'][i].cpu(),
                enabled['pred_boxes'][i].cpu(), indices[i])
            if amplitude is not None:
                record['amplitude'] = {key: value[i].tolist() for key, value in amplitude.items()}
            records.append(record)
        if batch_index % 10 == 0 and dist_utils.is_main_process():
            print(json.dumps(dict(batch=batch_index, local_images=len(records),
                                  fixed_matcher_calls=matcher_calls)), flush=True)
        del enabled, disabled, common, amplitude, samples

    local = dict(rank=dist_utils.get_rank(), records=records, batch_audits=batch_audits,
                 batches=len(batch_audits), matcher_calls=matcher_calls)
    gathered = dist_utils.all_gather(local)
    unique = {}
    evaluated_samples = 0
    for rank_record in gathered:
        for record in rank_record['records']:
            evaluated_samples += 1
            unique.setdefault(record['image_id'], record)
    rank_audits = [dict(rank=x['rank'], batches=x['batches'], matcher_calls=x['matcher_calls'],
                       passed=all(y['passed'] for y in x['batch_audits']),
                       mismatched_batches={key: sum(y['mismatched_batches'][key] for y in x['batch_audits'])
                                           for key in ('selected_indices', 'boxes_unact', 'enc_logits')},
                       errors=[e for y in x['batch_audits'] for e in y['errors']]) for x in gathered]
    if ablation_target == 'spatial':
        for rank_audit, rank_record in zip(rank_audits, gathered):
            rank_audit.update(
                original_content_preserved=all(y['original_content_preserved'] for y in rank_record['batch_audits']),
                ws_projection_calls=sum(y['ws_projection_calls'] for y in rank_record['batch_audits']))
    checks = dict(all_selection_audits_passed=all(x['passed'] for x in rank_audits),
                  one_match_per_batch=all(x['matcher_calls'] == x['batches'] for x in rank_audits),
                  full_validation_images=len(unique) == 548,
                  expected_gt_count=sum(x['total_gt'] for x in unique.values()) == 38759)
    report.update(checks=checks, rank_audits=rank_audits, unique_images=len(unique),
                  evaluated_samples=evaluated_samples, padding_samples_removed=evaluated_samples-len(unique),
                  deduplication='First rank occurrence of each image_id; every GT is counted once')
    if not all(checks.values()):
        raise RuntimeError('Fixed-query audit, matching count or complete dataset check failed')
    if dist_utils.is_main_process():
        ordered = [unique[key] for key in sorted(unique)]
        report['geometry'] = summarize_geometry(ordered)
        if ablation_target == 'spatial':
            from tools.query_spatial_amplitude import summarize_amplitude
            report['amplitude'] = summarize_amplitude(ordered, decompose=decompose)
        pairs_path = Path(args.output).with_suffix('.pairs.json.gz')
        pairs_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(pairs_path, 'wt', encoding='utf-8') as stream:
            json.dump(ordered, stream, allow_nan=False, separators=(',', ':'))
        report['fixed_pair_records'] = str(pairs_path.resolve())
    report['passed'] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--reference-cross', '--reference-ablation', dest='reference_cross', required=True)
    parser.add_argument('--ablation-target', choices=('content', 'spatial'), default='content')
    parser.add_argument('--decompose-spatial', action='store_true',
                        help='Measure gate and output projection separately during Ws-only ablation')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = dict(passed=False, checkpoint=str(Path(args.checkpoint).resolve()),
                  reference_cross=str(Path(args.reference_cross).resolve()),
                  config=str(Path(args.config).resolve()), seed=0,
                  interpretation='Fixed coarse-query assignment; no final-output rematching, '
                                 'no class/confidence filtering, not COCO AP or candidate coverage')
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
