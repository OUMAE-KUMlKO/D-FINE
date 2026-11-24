#!/usr/bin/env python3
"""Fixed-EMA three-arm COCO and fixed-query geometry evaluation of a Ws gate floor."""
import argparse
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_query_content_ablation import (
    METRIC_TOLERANCE, SelectionAudit, disabled_branch, load_trained_ema, metric_vector,
)
from tools.query_content_geometry import (
    image_geometry_record, normalized_target, selected_predictions, summarize_geometry,
)
from tools.query_spatial_gate_floor import spatial_gate_floor


def metric_delta(after, before):
    values = [100 * (a - b) for a, b in zip(metric_vector(after), metric_vector(before))]
    return dict(zip(('AP', 'AP50', 'AP75', 'APs', 'APm', 'APl'), values[:6]), all_12=values)


def _same_predictions(first, second):
    return all(torch.equal(first[key], second[key]) for key in ('pred_boxes', 'pred_logits'))


@torch.no_grad()
def run_triplet(model, samples, tau, check_identities=False):
    """Use one input for original ON, floor ON and floor Ws OFF; no GT enters the model."""
    audits = dict(floor=SelectionAudit(), off=SelectionAudit())
    common, outputs = {}, {}
    phase = 'original'

    def capture(module, inputs, output):
        if phase == 'original':
            common.update(selected_predictions(output))
            for audit in audits.values():
                audit(module, inputs, output)
        else:
            audits[phase](module, inputs, output)

    handle = model.frontend.register_forward_hook(capture)
    try:
        outputs['original'] = model(samples)
        phase = 'floor'
        audits[phase].begin_disabled()
        with spatial_gate_floor(model, tau) as floor_on:
            outputs['floor'] = model(samples)
        phase = 'off'
        audits[phase].begin_disabled()
        with spatial_gate_floor(model, tau) as floor_off:
            with disabled_branch(model, 'spatial') as ws_off:
                outputs['off'] = model(samples)
        content_preserved = bool(model.frontend.content_enabled)
    finally:
        handle.remove()

    identities = {}
    if check_identities:
        with spatial_gate_floor(model, 0.):
            zero_floor = model(samples)
        with disabled_branch(model, 'spatial'):
            unmodified_off = model(samples)
        identities = dict(zero_floor_matches_original=_same_predictions(zero_floor, outputs['original']),
                          floor_off_matches_unmodified_off=_same_predictions(unmodified_off, outputs['off']))
    results = {key: audit.result() for key, audit in audits.items()}
    passed = (all(x['passed'] and x['enabled_batches'] == x['disabled_batches'] == 1 for x in results.values())
              and content_preserved and floor_on['calls'] == floor_off['calls'] == ws_off['projection_calls'] == 1
              and floor_off['nonzero_correction_calls'] == 0 and floor_off['max_correction_abs'] == 0
              and all(identities.values()))
    return outputs, common, dict(passed=passed, selections=results, floor_on=dict(floor_on),
                                floor_off=dict(floor_off), ws_off_calls=ws_off['projection_calls'],
                                original_content_preserved=content_preserved, **identities)


@torch.no_grad()
def run(args, report):
    from src.core import YAMLConfig
    from src.misc import dist_utils

    reference = json.loads(Path(args.reference_ablation).read_text())
    if (reference.get('passed') is not True or reference.get('ablation_target') != 'spatial'
            or not reference.get('original_content_preserved')
            or Path(reference['checkpoint']).resolve() != Path(args.checkpoint).resolve()):
        raise ValueError('Expected a verified Ws-only reference for the same checkpoint')
    if args.tau != .01:
        raise ValueError('This approved experiment requires tau=0.01')
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected eight-GPU validation layout')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg = YAMLConfig(args.config)
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    if cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0:
        raise ValueError('DDF must remain disabled')
    if cfg.yaml_cfg['val_dataloader']['total_batch_size'] != 32:
        raise ValueError('Expected validation total batch size 32')
    model = cfg.model
    loaded = load_trained_ema(model, args.checkpoint)
    if (model.frontend.num_queries != 300 or not model.frontend.content_enabled
            or loaded['expected_metrics'] != reference['enabled_metrics']):
        raise ValueError('Expected the same 300-query trained content EMA')
    model.to(device).eval().requires_grad_(False)
    matcher = cfg.criterion.matcher.to(device).eval()
    postprocessor = cfg.postprocessor.to(device).eval()
    loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    if len(loader.dataset) != 548:
        raise ValueError('Expected the full 548-image validation set')
    evaluators = {name: deepcopy(cfg.evaluator) for name in ('original', 'floor', 'off')}
    for evaluator in evaluators.values():
        evaluator.cleanup()
    report.update(checkpoint_load=loaded, tau=args.tau, world_size=8, precision='FP32',
                  total_batch_size=32, inference_uses_gt=False,
                  arms=dict(original='Original Ws ON with learned gate',
                            floor='Ws ON; floor only the added spatial difference gate at 0.01',
                            off='Ws OFF under the same floor; correction must be zero'),
                  assignment='One match from common selected coarse boxes and C logits per batch; no final rematching',
                  geometry_field_meaning=dict(
                      floor_vs_original=dict(off='Original Ws ON', on='Floor Ws ON'),
                      floor_vs_off=dict(off='Ws OFF', on='Floor Ws ON')),
                  delta_units='AP percentage points; IoU in 0-1; edge errors in original image pixels',
                  matcher=dict(cost_class=matcher.cost_class, cost_bbox=matcher.cost_bbox,
                               cost_giou=matcher.cost_giou, alpha=matcher.alpha, gamma=matcher.gamma))
    records = dict(floor_vs_original=[], floor_vs_off=[])
    batch_audits = []
    for batch_index, (samples, targets) in enumerate(loader):
        samples = samples.to(device)
        input_size = tuple(samples.shape[-2:])
        if input_size != (640, 640):
            raise ValueError('Expected validation size 640x640')
        outputs, common, audit = run_triplet(model, samples, args.tau, check_identities=batch_index == 0)
        batch_audits.append(audit)
        original_sizes = torch.stack([t['orig_size'] for t in targets]).to(device)
        for name, output in outputs.items():
            predictions = postprocessor(output, original_sizes)
            evaluators[name].update({int(t['image_id'].item()): pred for t, pred in zip(targets, predictions)})
        match_targets = [{k: v.to(device) for k, v in normalized_target(t, input_size).items()} for t in targets]
        indices = matcher(common, match_targets)['indices']
        for i, target in enumerate(targets):
            for name, baseline in (('floor_vs_original', 'original'), ('floor_vs_off', 'off')):
                records[name].append(image_geometry_record(
                    int(target['image_id'].item()), target, input_size, common['pred_boxes'][i].cpu(),
                    outputs[baseline]['pred_boxes'][i].cpu(), outputs['floor']['pred_boxes'][i].cpu(), indices[i]))
        if batch_index % 10 == 0 and dist_utils.is_main_process():
            print(json.dumps(dict(batch=batch_index, local_images=len(records['floor_vs_original']))), flush=True)
        del outputs, common, samples

    local = dict(rank=dist_utils.get_rank(), records=records, batches=len(batch_audits),
                 passed=all(x['passed'] for x in batch_audits),
                 first_batch_identities={key: batch_audits[0][key] for key in
                    ('zero_floor_matches_original', 'floor_off_matches_unmodified_off')},
                 original_content_preserved=all(x['original_content_preserved'] for x in batch_audits),
                 floor_on_calls=sum(x['floor_on']['calls'] for x in batch_audits),
                 floor_on_nonzero_calls=sum(x['floor_on']['nonzero_correction_calls'] for x in batch_audits),
                 floor_off_nonzero_calls=sum(x['floor_off']['nonzero_correction_calls'] for x in batch_audits),
                 ws_off_calls=sum(x['ws_off_calls'] for x in batch_audits))
    gathered = dist_utils.all_gather(local)
    unique = {name: {} for name in records}
    evaluated = 0
    for rank_record in gathered:
        evaluated += len(rank_record['records']['floor_vs_original'])
        for name in records:
            for record in rank_record['records'][name]:
                unique[name].setdefault(record['image_id'], record)
    checks = dict(all_rank_audits_passed=all(x['passed'] for x in gathered),
                  full_validation_images=all(len(x) == 548 for x in unique.values()),
                  expected_gt_count=sum(x['total_gt'] for x in unique['floor_vs_original'].values()) == 38759,
                  floor_acted=any(x['floor_on_nonzero_calls'] > 0 for x in gathered))
    report.update(checks=checks, unique_images=len(unique['floor_vs_original']), evaluated_samples=evaluated,
                  padding_samples_removed=evaluated-len(unique['floor_vs_original']),
                  rank_audits=[{k: v for k, v in x.items() if k != 'records'} for x in gathered])
    if not all(checks.values()):
        raise RuntimeError('Intervention, fixed selection or dataset checks failed')

    metrics = {}
    for name, evaluator in evaluators.items():
        evaluator.synchronize_between_processes()
        evaluator.accumulate()
        if dist_utils.is_main_process():
            print(f'COCO arm: {name}', flush=True)
        evaluator.summarize()
        metrics[name] = dict(coco_eval_bbox=evaluator.coco_eval['bbox'].stats.tolist())
    deviations = {name: [abs(a-b) for a, b in zip(metric_vector(metrics[name]), metric_vector(expected))]
                  for name, expected in [('original', reference['enabled_metrics']), ('off', reference['disabled_metrics'])]}
    reference_ok = all(max(x) <= METRIC_TOLERANCE for x in deviations.values())
    report.update(metrics=metrics, reference_metric_deviations=deviations,
                  original_and_off_match_reference=reference_ok,
                  differences=dict(floor_minus_original=metric_delta(metrics['floor'], metrics['original']),
                                   floor_minus_off=metric_delta(metrics['floor'], metrics['off']),
                                   original_minus_off=metric_delta(metrics['original'], metrics['off'])))
    if not reference_ok:
        raise RuntimeError('Original ON or Ws OFF failed to reproduce the reference metrics')
    if dist_utils.is_main_process():
        ordered = {name: [images[k] for k in sorted(images)] for name, images in unique.items()}
        report['geometry'] = {name: summarize_geometry(images) for name, images in ordered.items()}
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
    parser.add_argument('--reference-ablation', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--tau', type=float, default=.01)
    args = parser.parse_args()
    report = dict(passed=False, checkpoint=str(Path(args.checkpoint).resolve()),
                  config=str(Path(args.config).resolve()), reference_ablation=str(Path(args.reference_ablation).resolve()),
                  seed=0, interpretation='Fixed EMA; only the Ws-induced hidden difference receives a gate floor')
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
            output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
            print(json.dumps(dict(passed=report['passed'], output=str(output), error=report.get('error'))), flush=True)
        if failed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
