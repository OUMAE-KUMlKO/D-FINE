#!/usr/bin/env python3
"""Final raw tangent ON/OFF geometry and saturation; no COCO/AP recomputation."""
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
from tools.evaluate_boundary_first_sampling import (
    DiagnosticLoader, SamplingCapture, STAGES, _cpu, stage_geometry_records, summarize_sampling,
)
from tools.evaluate_query_condition_sampling import compare_conditions, metric_difference
from tools.evaluate_query_content_ablation import metric_vector
from tools.probe_tangent_sampling import _frontend_snapshot, _compare_frontend
from tools.query_content_geometry import normalized_target, selected_predictions, summarize_geometry
from tools.train_tangent_sampling import HEAD_WEIGHT, SOURCE_CHECKPOINT


def load_final_raw(model, checkpoint_path, training_metrics):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if (checkpoint.get('checkpoint_role') != 'tangent_sampling_frozen_base_head_training'
            or checkpoint.get('epoch') != 39 or checkpoint.get('completed_epochs') != 40
            or checkpoint.get('source_epoch') != 83
            or checkpoint.get('trainable_keys') != [HEAD_WEIGHT]
            or Path(checkpoint.get('source_checkpoint', '')).resolve() != SOURCE_CHECKPOINT):
        raise ValueError('Expected the 40th-epoch tangent raw checkpoint on sampling84 EMA')
    rows = [json.loads(line) for line in Path(training_metrics).read_text().splitlines() if line.strip()]
    if len(rows) != 40 or [row['completed_epochs'] for row in rows] != list(range(1, 41)):
        raise ValueError('Expected the complete 40-epoch training metric log')
    row = rows[-1]
    if (not all(item['frozen_base_unchanged'] and item['bn_buffers_unchanged']
                and item['raw_off_max_deviation'] == 0 for item in rows)
            or metric_vector(row['raw_metrics']) != metric_vector(checkpoint['raw_metrics'])):
        raise ValueError('Checkpoint raw metrics or frozen-base training audit mismatch')
    model.load_state_dict(checkpoint['model'], strict=True)
    return dict(component='model', epoch=39, completed_epochs=40, source_epoch=83,
        strict_load=True, state_tensors=len(checkpoint['model']),
        referenced_on_metrics=row['raw_metrics'], referenced_off_metrics=row['off_metrics'],
        referenced_on_minus_off=metric_difference(row['raw_metrics'], row['off_metrics']),
        ap_recomputed=False, training_metrics=str(Path(training_metrics).resolve()))


def tangent_statistics(on, off):
    """Per-query values keep query IDs available for GT-size stratification."""
    old, added = on['old_logits'].double(), on['new_logits'].double()
    if not torch.equal(on['old_logits'], off['old_logits']):
        raise ValueError('Tangent switch changed original spatial projection')
    if not torch.equal(on['tangent_detail'], off['tangent_detail']):
        raise ValueError('Tangent switch changed its evidence input')
    values = dict(old_logit_mean_abs=old.abs().mean(-1), new_logit_mean_abs=added.abs().mean(-1),
        old_logit_rms=old.square().mean(-1).sqrt(), new_logit_rms=added.square().mean(-1).sqrt(),
        combined_logit_mean_abs=(old + added).abs().mean(-1))
    for label, snapshot, logits in (('on', on, old + added), ('off', off, old)):
        actual = snapshot['delta_pixels'].double().flatten(2) / 2.
        if not torch.allclose(actual, logits.tanh(), atol=2e-7, rtol=2e-6):
            raise ValueError(f'{label} observed offsets differ from captured tanh logits')
        values[label + '_saturation_ge_0_95'] = (actual.abs() >= .95).double().mean(-1)
        values[label + '_saturation_ge_0_99'] = (actual.abs() >= .99).double().mean(-1)
        values[label + '_tanh_derivative_mean'] = (1 - actual.square()).mean(-1)
        values[label + '_offset_mean_abs_px'] = snapshot['delta_pixels'].double().flatten(2).abs().mean(-1)
    if not all(bool(torch.isfinite(value).all()) for value in values.values()):
        raise ValueError('Nonfinite tangent statistics')
    return values


class TangentCapture(SamplingCapture):
    """Reuse event readers, retaining only one batch for paired inference."""
    def frontend(self, _module, _inputs, output):
        self.current['common'] = selected_predictions(output)
        self.current['frontend_state'] = _frontend_snapshot(output)
        self.current['enc_logits'] = _cpu(output['enc_logits'])

    def observe(self, event, payload):
        super().observe(event, payload)
        if event == 'sampling_input':
            self.current['tangent_detail'] = _cpu(payload['tangent_detail'])
        elif event == 'first_attention':
            if not torch.equal(payload['attention_weights'], payload['original_attention_weights']):
                raise ValueError('Tangent path changed attention weights')

    def projection(self, key):
        def observe(_module, _inputs, output):
            if key in self.current:
                raise ValueError(f'Duplicate first-sampling projection: {key}')
            self.current[key] = _cpu(output)
        return observe

    def snapshot(self, model, samples, enabled):
        self.current = {}
        model.first_sampling_head.tangent_enabled = enabled
        output = model(samples)
        self.current['final'] = _cpu(output['pred_boxes'])
        if self.errors:
            raise ValueError(str(self.errors))
        if enabled and 'new_logits' not in self.current:
            raise ValueError('ON pass omitted tangent projection')
        if not enabled and 'new_logits' in self.current:
            raise ValueError('OFF pass executed tangent projection')
        return self.current


@contextmanager
def observe_model(model, loader, matcher):
    head = model.first_sampling_head
    previous = model.first_sampling_enabled, head.tangent_enabled, model.first_sampling_observer
    capture = TangentCapture(loader, matcher)
    handles = [model.frontend.register_forward_hook(capture.frontend),
        model.decoder.query_pos_head.register_forward_hook(capture.qpos),
        head.projection.register_forward_hook(capture.projection('old_logits')),
        head.tangent_projection.register_forward_hook(capture.projection('new_logits'))]
    model.first_sampling_enabled, model.first_sampling_observer = True, capture.observe
    try:
        yield capture
    finally:
        for handle in handles:
            handle.remove()
        model.first_sampling_enabled, head.tangent_enabled, model.first_sampling_observer = previous


@torch.no_grad()
def paired_batch(model, capture, samples, targets):
    on = capture.snapshot(model, samples, True)
    off = capture.snapshot(model, samples, False)
    _compare_frontend(on['frontend_state'], off['frontend_state'])
    checks, values = compare_conditions(on, off, capture.loader.input_size_hw)
    checks['frontend_all_exported_tensors_equal'] = True
    checks['tangent_detail_equal'] = torch.equal(on['tangent_detail'], off['tangent_detail'])
    checks['old_projection_equal'] = torch.equal(on['old_logits'], off['old_logits'])
    if not all(checks.values()):
        raise ValueError(f'Protected input or coordinate audit failed: {checks}')
    values.update(tangent_statistics(on, off))
    common = on['common']
    normalized = [{key: value.to(samples.device) for key, value in
                   normalized_target(target, capture.loader.input_size_hw).items()} for target in targets]
    indices = capture.matcher(common, normalized)['indices']
    capture.matcher_calls += 1
    coarse = _cpu(common['pred_boxes'])
    records = stage_geometry_records(targets, capture.loader.input_size_hw, coarse, off, on, indices)
    height, width = capture.loader.input_size_hw
    small = coarse[..., 2] * width * coarse[..., 3] * height < 32**2
    for i, record in enumerate(records):
        record['sampling'] = {key: value[i].tolist() for key, value in values.items()}
        record['predicted_small'] = small[i].tolist()
    capture.current = {}
    return records, checks


def summarize_matched_sampling(records):
    """Sample/activation summaries for matched GT, not predicted box area."""
    gathered = {key: [] for key in records[0]['sampling']}
    areas = []
    for record in records:
        geometry = record['stages']['final']
        indices = torch.tensor(geometry['query_indices'], dtype=torch.long)
        areas.extend(geometry['matched_gt_area'])
        for key in gathered:
            gathered[key].append(torch.tensor(record['sampling'][key], dtype=torch.float64)[indices])
    areas = torch.tensor(areas, dtype=torch.float64)
    groups = {}
    for group, mask in dict(overall=torch.ones(len(areas), dtype=torch.bool), small=areas < 1024,
            medium=(areas >= 1024) & (areas < 9216), large=areas >= 9216).items():
        values = dict(matched_gt=int(mask.sum()))
        for key, parts in gathered.items():
            data = torch.cat(parts)[mask]
            values[key] = (dict(mean=float(data.mean()), median=float(data.quantile(.5)),
                p90=float(data.quantile(.9)), maximum=float(data.max())) if len(data)
                else dict(mean=None, median=None, p90=None, maximum=None))
        groups[group] = values
    return dict(groups=groups, area_source='Original annotation GT area for the fixed matched pairs')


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
    head = model.first_sampling_head
    if (head is None or not model.first_sampling_enabled or head.max_pixels != 2.
            or head.query_projection is not None or head.tangent_projection is None
            or tuple(head.tangent_projection.weight.shape) != (48, 1152)
            or model.second_sampling_head is not None or model.first_weight_head is not None
            or model.frontend.num_queries != 300 or model.frontend.content_head is not None):
        raise ValueError('Expected only tangent-detail sampling on the original first-sampling model')
    model.float().to(device).eval().requires_grad_(False)
    matcher = cfg.criterion.to(device).eval().matcher
    loader = DiagnosticLoader(dist_utils.warp_loader(cfg.val_dataloader, shuffle=False))
    if len(loader.loader.dataset) != 548:
        raise ValueError('Expected full 548-image validation set')
    records, batch_checks = [], []
    with observe_model(model, loader, matcher) as capture:
        for index, (samples, targets) in enumerate(loader):
            current, checks = paired_batch(model, capture, samples.to(device), targets)
            records.extend(current)
            batch_checks.append(checks)
            if index % 5 == 0:
                print(json.dumps(dict(batch=index+1, batches=len(loader), paired_images=len(records))), flush=True)
        local = dict(records=records, batches=len(batch_checks), matcher_calls=capture.matcher_calls,
            input_invariants={key: all(item[key] for item in batch_checks) for key in batch_checks[0]},
            rank=dist_utils.get_rank(), passed=bool(batch_checks) and len(batch_checks)==capture.matcher_calls)
    gathered = dist_utils.all_gather(local)
    unique, observed = {}, 0
    for item in gathered:
        for record in item['records']:
            observed += 1
            unique.setdefault(record['image_id'], record)
    ordered = [unique[key] for key in sorted(unique)]
    checks = dict(all_rank_audits_passed=all(item['passed'] and all(item['input_invariants'].values()) for item in gathered),
        full_validation_images=len(ordered)==548,
        expected_gt_count=sum(record['stages']['final']['total_gt'] for record in ordered)==38759)
    report.update(checkpoint_load=loaded, checks=checks, ap_recomputed=False,
        world_size=8, precision='FP32', total_batch_size=32, unique_images=len(ordered),
        evaluated_samples=observed, padding_samples_removed=observed-len(ordered),
        rank_audits=[{key:value for key,value in item.items() if key!='records'} for item in gathered],
        assignment='One ON C-coarse Hungarian assignment per batch, reused for OFF and pre_boxes/first_g5/final',
        stage_definitions=dict(pre_boxes='First decoder pre-box before G5', first_g5='After first G5 layer', final='Final decoder boxes'),
        saturation_definition='Fraction over 48 head/point/axis coordinates per query; abs(delta/2)>=0.95 or >=0.99',
        derivative_definition='Mean 1-tanh(logit)^2; derivative with respect to pre-tanh logit, before multiplying by 2 pixels',
        geometry_units='Original-image pixels for edges, annotation area for GT sizes; input pixels for sampling offsets',
        inference_uses_gt=False, original_first_sampling_always_enabled=True)
    if not all(checks.values()):
        raise ValueError('Full validation or paired audit failed')
    if dist_utils.is_main_process():
        report['geometry'] = {stage:summarize_geometry([record['stages'][stage] for record in ordered]) for stage in STAGES}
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
    for name in ('config', 'checkpoint', 'training-metrics', 'output'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    report = dict(passed=False, checkpoint=str(Path(args.checkpoint).resolve()),
        config=str(Path(args.config).resolve()), seed=0, ap_recomputed=False,
        interpretation='Only the final raw tangent term is switched; original C/first sampling/G5 remain enabled')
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
