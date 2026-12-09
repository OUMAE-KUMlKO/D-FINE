#!/usr/bin/env python3
"""Fixed C-coarse assignment geometry for source, detach A and reference-gradient B."""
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
from tools.evaluate_boundary_first_sampling import DiagnosticLoader, SamplingCapture, STAGES, _cpu, stage_geometry_records
from tools.evaluate_query_condition_sampling import compare_conditions, metric_difference
from tools.evaluate_query_content_ablation import metric_vector
from tools.probe_tangent_sampling import _frontend_snapshot, _compare_frontend
from tools.query_content_geometry import normalized_target, selected_predictions, summarize_geometry, _summarize_pairs
from tools.train_pre_reference_grad import HEAD_WEIGHT, build_model

COMPARISONS = {'a_minus_source':('a','source'), 'b_minus_source':('b','source'), 'b_minus_a':('b','a')}


def load_arm(path, source, source_checkpoint, enabled):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if (checkpoint.get('checkpoint_role') != 'pre_reference_gradient_sampling_frozen_base_training'
            or checkpoint.get('epoch') != 0 or checkpoint.get('completed_epochs') != 1
            or checkpoint.get('source_epoch') != 83 or checkpoint.get('trainable_keys') != [HEAD_WEIGHT]
            or checkpoint.get('pre_reference_grad') != enabled
            or Path(checkpoint.get('source_checkpoint', '')).resolve() != Path(source_checkpoint).resolve()):
        raise ValueError('Expected the matching one-epoch raw A/B checkpoint on source84 EMA')
    state = checkpoint['model']
    if set(state) != set(source):
        raise ValueError('Arm state keys differ from source')
    for key, expected in source.items():
        actual = state[key]
        if (not isinstance(actual, torch.Tensor) or actual.shape != expected.shape
                or actual.dtype != expected.dtype or (key != HEAD_WEIGHT and not torch.equal(actual, expected))):
            raise ValueError(f'Arm changed protected source tensor: {key}')
    weight = state[HEAD_WEIGHT]
    if not torch.isfinite(weight).all() or torch.equal(weight, source[HEAD_WEIGHT]):
        raise ValueError('Expected a finite changed We')
    metric_vector(checkpoint['raw_metrics'])
    return weight.clone(), dict(checkpoint=str(Path(path).resolve()), component='model',
        pre_reference_grad_during_training=enabled, source_epoch=83, completed_epochs=1,
        all_non_we_tensors_equal_source=True, strict_state_keys=True,
        referenced_raw_metrics=checkpoint['raw_metrics'], ap_recomputed=False)


class ReferenceCapture(SamplingCapture):
    def frontend(self, _module, _inputs, output):
        self.current['common'] = selected_predictions(output)
        self.current['frontend_state'] = _frontend_snapshot(output)
        self.current['enc_logits'] = _cpu(output['enc_logits'])

    def snapshot(self, model, samples, weight):
        self.current = {}
        model.first_sampling_head.projection.weight.copy_(weight)
        output = model(samples)
        self.current['final'] = _cpu(output['pred_boxes'])
        if self.errors:
            raise ValueError(str(self.errors))
        return self.current


@contextmanager
def observe_model(model, loader, matcher):
    previous = model.first_sampling_observer
    capture = ReferenceCapture(loader, matcher)
    handles = [model.frontend.register_forward_hook(capture.frontend),
               model.decoder.query_pos_head.register_forward_hook(capture.qpos)]
    model.first_sampling_observer = capture.observe
    try:
        yield capture
    finally:
        for handle in handles:
            handle.remove()
        model.first_sampling_observer = previous


@torch.no_grad()
def triplet_batch(model, capture, samples, targets, weights):
    snapshots = {name:capture.snapshot(model, samples, weights[name]) for name in ('source','a','b')}
    checks = {}
    for name in ('a','b'):
        _compare_frontend(snapshots['source']['frontend_state'], snapshots[name]['frontend_state'])
        current, _ = compare_conditions(snapshots[name], snapshots['source'], capture.loader.input_size_hw)
        checks.update({name+'_'+key:value for key,value in current.items()})
        checks[name+'_frontend_all_exported_tensors_equal'] = True
    if not all(checks.values()):
        raise ValueError(f'Protected C input / sampling coordinate audit failed: {checks}')
    common = snapshots['source']['common']
    normalized = [{key:value.to(samples.device) for key,value in
        normalized_target(target, capture.loader.input_size_hw).items()} for target in targets]
    indices = capture.matcher(common, normalized)['indices']
    capture.matcher_calls += 1
    coarse = _cpu(common['pred_boxes'])
    comparisons = {name:stage_geometry_records(targets, capture.loader.input_size_hw, coarse,
        snapshots[before], snapshots[after], indices) for name,(after,before) in COMPARISONS.items()}
    records = [dict(image_id=int(target['image_id'].item()),
        source_final_iou=comparisons['a_minus_source'][i]['stages']['final']['off_iou'],
        comparisons={name:rows[i] for name,rows in comparisons.items()}) for i,target in enumerate(targets)]
    capture.current = {}
    return records, checks


def canonical_records(gathered):
    unique, observed = {}, 0
    for rank in gathered:
        for record in rank['records']:
            observed += 1
            unique.setdefault(record['image_id'], record)
    return [unique[key] for key in sorted(unique)], observed


def summarize_comparison(records, comparison):
    source_final = torch.tensor([v for record in records for v in record['source_final_iou']], dtype=torch.float64)
    quality = {'lt_0_5':source_final < .5, '0_5_to_0_75':(source_final >= .5) & (source_final < .75),
               'ge_0_75':source_final >= .75}
    result = {}
    for stage in STAGES:
        rows = [record['comparisons'][comparison]['stages'][stage] for record in records]
        summary = summarize_geometry(rows)
        values = {key:torch.tensor([v for row in rows for v in row[key]], dtype=torch.float64)
            for key in ('matched_gt_area','coarse_iou','off_iou','on_iou','off_edge_abs_px','on_edge_abs_px')}
        for key in ('off_edge_abs_px','on_edge_abs_px'):
            values[key] = values[key].reshape(-1,4)
        sizes = {'overall':torch.ones(len(source_final), dtype=torch.bool), 'small':values['matched_gt_area'] < 1024}
        summary['source_final_iou_strata'] = {size:{name:_summarize_pairs(values, mask & qmask, None)
            for name,qmask in quality.items()} for size,mask in sizes.items()}
        summary['source_final_strata_definition'] = 'Same source final IoU per matched pair for all stages/comparisons; unmatched GT have no stratum'
        result[stage] = summary
    return result


@torch.no_grad()
def run(args, report):
    from src.misc import dist_utils
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected eight GPU processes')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg, model, provenance = build_model(args.config, args.source_checkpoint, pre_reference_grad=False)
    if cfg.yaml_cfg['val_dataloader']['total_batch_size'] != 32 or getattr(model,'requires_gt',False):
        raise ValueError('Expected validation batch32 and inference without GT')
    source = model.state_dict()
    weights = {'source':source[HEAD_WEIGHT].clone()}
    loaded = {}
    for name,path,enabled in (('a',args.arm0_checkpoint,False),('b',args.arm1_checkpoint,True)):
        weights[name], loaded[name] = load_arm(path, source, args.source_checkpoint, enabled)
    del source
    weights = {name:weight.to(device) for name,weight in weights.items()}
    model.float().to(device).eval().requires_grad_(False)
    matcher = cfg.criterion.to(device).eval().matcher
    loader = DiagnosticLoader(dist_utils.warp_loader(cfg.val_dataloader, shuffle=False))
    if len(loader.loader.dataset) != 548:
        raise ValueError('Expected all 548 validation images')
    records, batch_checks = [], []
    with observe_model(model, loader, matcher) as capture:
        for index,(samples,targets) in enumerate(loader):
            current, checks = triplet_batch(model, capture, samples.to(device), targets, weights)
            records.extend(current); batch_checks.append(checks)
            if index % 5 == 0:
                print(json.dumps(dict(batch=index+1,batches=len(loader),triplet_images=len(records))),flush=True)
        local = dict(records=records, rank=dist_utils.get_rank(), batches=len(batch_checks),
            matcher_calls=capture.matcher_calls, passed=bool(batch_checks) and len(batch_checks)==capture.matcher_calls,
            input_invariants={key:all(row[key] for row in batch_checks) for key in batch_checks[0]})
    gathered = dist_utils.all_gather(local)
    ordered, observed = canonical_records(gathered)
    checks = dict(all_rank_audits_passed=all(row['passed'] and all(row['input_invariants'].values()) for row in gathered),
        full_validation_images=len(ordered)==548,
        expected_gt_count=sum(row['comparisons']['a_minus_source']['stages']['final']['total_gt'] for row in ordered)==38759)
    report.update(source_checkpoint_load=provenance, arm_checkpoint_loads=loaded, checks=checks,
        world_size=8, precision='FP32', total_batch_size=32, unique_images=len(ordered), evaluated_samples=observed,
        padding_samples_removed=observed-len(ordered), deduplication='First occurrence in gathered rank order',
        assignment='One source C-coarse Hungarian assignment per batch, reused for all three weights and all three stages',
        rank_audits=[{key:value for key,value in row.items() if key!='records'} for row in gathered],
        stage_definitions=dict(pre_boxes='First decoder pre-box before G5',first_g5='After first G5 layer',final='Final decoder boxes'),
        geometry_units='Original-image pixels for four edges; original annotation area for GT sizes',
        inference_uses_gt=False, original_first_sampling_always_enabled=True, ap_recomputed=False)
    if not all(checks.values()):
        raise ValueError('Triplet full-validation audit failed')
    if dist_utils.is_main_process():
        metrics = {'source':provenance['expected_metrics'], **{name:loaded[name]['referenced_raw_metrics'] for name in ('a','b')}}
        report['referenced_metrics'] = metrics
        report['referenced_metric_differences'] = {name:metric_difference(metrics[after], metrics[before])
            for name,(after,before) in COMPARISONS.items()}
        report['geometry'] = {name:summarize_comparison(ordered,name) for name in COMPARISONS}
        pairs = Path(args.output).with_name('pairs.json.gz')
        pairs.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(pairs,'wt',encoding='utf-8') as stream:
            json.dump(ordered,stream,allow_nan=False,separators=(',',':'))
        report['fixed_pair_records'] = str(pairs.resolve())
    report['passed'] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config','source-checkpoint','arm0-checkpoint','arm1-checkpoint','output'):
        parser.add_argument('--'+name,required=True)
    args = parser.parse_args()
    report = dict(passed=False,ap_recomputed=False)
    try:
        run(args,report)
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if int(os.environ.get('RANK',0)) == 0:
            path = Path(args.output)
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
