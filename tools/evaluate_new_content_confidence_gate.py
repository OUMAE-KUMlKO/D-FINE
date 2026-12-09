#!/usr/bin/env python3
"""Post-hoc inference comparison of C-confidence and equal-energy new-residual gates."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.diagnose_single_content_evidence import (
    ContextLoader, cpu, fixed_coarse_pairs, fixed_pair_metrics, unique_records, write_records)

ARMS = ('confidence', 'energy_matched')


def gate_new_delta(delta, confidence, mode):
    if mode not in ARMS or confidence.shape != delta.shape[:2]:
        raise ValueError('Expected per-query confidence and an approved gate mode')
    query_energy = delta.double().square().sum(-1)
    native_energy = query_energy.sum(-1)
    target_energy = (confidence.double().square()*query_energy).sum(-1)
    alpha = torch.where(native_energy > 0,
        (target_energy/native_energy.clamp_min(torch.finfo(torch.float64).tiny)).sqrt(),
        torch.zeros_like(native_energy))
    coefficients = confidence if mode == 'confidence' else alpha[:, None]
    gated = delta*coefficients.to(delta.dtype)[..., None]
    actual_energy = gated.double().square().sum((1, 2))
    torch.testing.assert_close(actual_energy, target_energy, rtol=5e-6, atol=1e-12)
    return gated, dict(native_energy=native_energy, target_energy=target_energy,
                       gated_energy=actual_energy, alpha=alpha)


class GateProbe:
    def __init__(self, model):
        self.cache, self.records = {}, {}
        self.handles = [model.frontend.register_forward_hook(self.frontend),
            model.boundary_content.head.register_forward_hook(self.old_head),
            model.boundary_content.point_head.register_forward_hook(self.new_head),
            model.register_forward_hook(self.after_model)]

    def start_batch(self, targets, input_hw, index):
        self.targets, self.input_hw, self.batch_index = targets, input_hw, index
        self.image_ids = [int(target['image_id'].item()) for target in targets]
        self.c_calls = self.point_calls = 0

    def frontend(self, _module, _inputs, output):
        self.c_calls += 1
        selected = output['pool']['selected_local']
        logits = output['enc_logits'].gather(1, selected[..., None].expand(-1, -1, output['enc_logits'].shape[-1]))
        self.confidence = logits.sigmoid().amax(-1)
        selected, coarse, scores = cpu(selected), cpu(output['boxes_unact'].sigmoid()), cpu(self.confidence)
        for index, image_id in enumerate(self.image_ids):
            values = dict(selected=selected[index], coarse=coarse[index], scores=scores[index])
            if self.arm == 'confidence':
                self.cache.setdefault(image_id, values)
                self.records.setdefault(image_id, dict(image_id=image_id, arms={}))
            elif any(not torch.equal(value, self.cache[image_id][key]) for key, value in values.items()):
                raise RuntimeError('C selection/coarse boxes/confidence changed between gate arms')

    def old_head(self, _module, _inputs, output):
        if self.batch_index != 0: return
        if self.arm == 'confidence': self.first_old_output = cpu(output)
        elif not torch.equal(cpu(output), self.first_old_output):
            raise RuntimeError('The retained old content head output changed')

    def new_head(self, _module, _inputs, output):
        self.point_calls += 1
        if self.batch_index == 0:
            if self.arm == 'confidence': self.first_native_delta = cpu(output)
            elif not torch.equal(cpu(output), self.first_native_delta):
                raise RuntimeError('Native new-head delta changed before applying the gates')
        gated, details = gate_new_delta(output, self.confidence, self.arm)
        for index, image_id in enumerate(self.image_ids):
            row = {key: float(value[index]) for key, value in details.items()}
            row['mean_c_confidence'] = float(self.confidence[index].mean())
            if self.arm == 'energy_matched':
                first = self.records[image_id]['arms']['confidence']
                torch.testing.assert_close(torch.tensor(row['native_energy'], dtype=torch.float64),
                    torch.tensor(first['native_energy'], dtype=torch.float64), rtol=1e-7, atol=1e-12)
                torch.testing.assert_close(torch.tensor(row['gated_energy'], dtype=torch.float64),
                    torch.tensor(first['gated_energy'], dtype=torch.float64), rtol=5e-6, atol=1e-12)
            self.records[image_id]['arms'][self.arm] = row
        return gated

    def after_model(self, _module, _inputs, output):
        if self.c_calls != 1 or self.point_calls != 1:
            raise RuntimeError('Expected exactly one C selection and one new-head call')
        for index, (image_id, target) in enumerate(zip(self.image_ids, self.targets)):
            cached, record = self.cache[image_id], self.records[image_id]
            if self.arm == 'confidence' and 'pairs' not in cached:
                cached['pairs'] = fixed_coarse_pairs(cached['coarse'], target, self.input_hw)
                record['pairs'] = {key: value.tolist() for key, value in cached['pairs'].items() if key != 'gt_boxes'}
                record['gt_count'] = len(target['labels'])
            record['arms'][self.arm].update(fixed_pair_metrics(
                output['pred_boxes'][index], output['pred_logits'][index], cached['pairs']))

    def close(self):
        for handle in self.handles: handle.remove()


def attach_reference(records, path):
    with gzip.open(path, 'rt') as stream:
        reference = {row['image_id']: row for row in (json.loads(line) for line in stream)}
    if set(reference) != {row['image_id'] for row in records}:
        raise ValueError('Reference and current unique validation images differ')
    for row in records:
        source = reference[row['image_id']]
        for key in ('query_ids', 'gt_ids', 'gt_labels', 'gt_area', 'coarse_iou'):
            if not torch.equal(torch.tensor(row['pairs'][key]), torch.tensor(source['pairs'][key])):
                raise ValueError(f'Fixed C correspondence differs from the reference: {row["image_id"]}/{key}')
        row['arms']['ungated'] = {key: source['arms']['correct'][key]
                                 for key in ('final_iou', 'gt_score', 'gt_rank', 'class_correct')}


def summarize_pairs(records):
    areas = torch.tensor([value for row in records for value in row['pairs']['gt_area']])
    coarse = torch.tensor([value for row in records for value in row['pairs']['coarse_iou']])
    masks = dict(all_pairs=torch.ones(len(areas), dtype=torch.bool), small_all=areas < 1024,
        small_coarse_iou_lt_0_5=(areas < 1024) & (coarse < .5),
        small_coarse_iou_ge_0_5=(areas < 1024) & (coarse >= .5))
    values = {arm: {key: torch.tensor([value for row in records for value in row['arms'][arm][key]],
                                    dtype=torch.float64)
                    for key in ('final_iou', 'gt_score', 'gt_rank', 'class_correct')}
              for arm in (*ARMS, 'ungated')}
    result = {}
    for first, second in (('confidence', 'ungated'), ('energy_matched', 'ungated'), ('confidence', 'energy_matched')):
        result[f'{first}_minus_{second}'] = {
            name: dict(pairs=int(mask.sum()), mean_differences={
                key: float((values[first][key]-values[second][key])[mask].mean()) if bool(mask.any()) else None
                for key in values[first]}) for name, mask in masks.items()}
    return result


@torch.no_grad()
def run(args):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate
    from tools.preflight_query_boundary_point_content import restore_retained_weights
    from tools.query_boundary_point_content import install_boundary_point_content
    from tools.train_boundary_query import write_json
    from tools.train_query_full80 import validate_protocol

    dist_utils.setup_distributed(seed=0)
    output, failed, probe = Path(args.output_dir), False, None
    try:
        if dist_utils.get_world_size() != 8: raise ValueError('Expected one eight-GPU evaluation node')
        if dist_utils.is_main_process(): output.mkdir(parents=True, exist_ok=False)
        torch.distributed.barrier()
        cfg = YAMLConfig(args.config)
        validate_protocol(cfg, 'sampling')
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        model = cfg.model
        bridge = install_boundary_point_content(model)
        base = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        if base.get('epoch') != 87 or len(base['ema']['module']) != 1284:
            raise ValueError('Expected the single-layer epoch88 EMA baseline')
        restore_retained_weights(model, base['ema']['module'])
        del base
        head = torch.load(args.head_checkpoint, map_location='cpu', weights_only=False)
        if (head.get('aggregation_order') != 'pooled' or head.get('arm') != 'pooled'
                or head.get('completed_epochs') != 2 or head.get('epoch') != 1 or head.get('data_epoch') != 89
                or head.get('seed') != 0 or head.get('initialization_component') != 'ema'
                or Path(head.get('source_checkpoint', '')).resolve() != Path(args.checkpoint).resolve()
                or not isinstance(head.get('metrics'), list) or len(head['metrics']) != 12):
            raise ValueError('Expected the fixed pooled epoch02 head and unchanged base source')
        bridge.point_head.load_state_dict(head['head_state'], strict=True)
        bridge.point_head.aggregation_order = 'pooled'
        native_metrics = head['metrics']
        del head
        reference_summary = json.loads((Path(args.reference_records).parent/'summary.json').read_text())
        if (not reference_summary.get('passed')
                or Path(reference_summary['head_checkpoint']).resolve() != Path(args.head_checkpoint).resolve()
                or max(abs(a-b) for a, b in zip(reference_summary['expected_head_metrics'], native_metrics)) > 1e-8):
            raise ValueError('Reference records must come from the exact selected ungated head')
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', dist_utils.get_rank())))
        model.float().to(device).eval().requires_grad_(False)
        criterion, postprocessor = cfg.criterion.to(device).eval(), cfg.postprocessor.to(device).eval()
        loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(loader.dataset) != 548: raise ValueError('Expected all548 validation images')
        probe = GateProbe(model)
        contextual = ContextLoader(loader, probe)
        metrics = {}
        for arm in ARMS:
            probe.arm = arm
            result, _ = evaluate(model, criterion, postprocessor, contextual, cfg.evaluator,
                                  device, epoch=89, use_wandb=False)
            metrics[arm] = result['coco_eval_bbox']
            if len(metrics[arm]) != 12: raise RuntimeError('Expected all12 gate metrics')
            if dist_utils.is_main_process():
                write_json(output/f'{arm}_metrics.json', dict(metrics=metrics[arm],
                    minus_ungated_metric_points=[100*(a-b) for a, b in zip(metrics[arm], native_metrics)]))
        write_records(output/f'records_rank{dist_utils.get_rank()}.jsonl.gz', list(probe.records.values()))
        torch.distributed.barrier()
        if dist_utils.is_main_process():
            shards = []
            for rank in range(8):
                with gzip.open(output/f'records_rank{rank}.jsonl.gz', 'rt') as stream:
                    shards.append([json.loads(line) for line in stream])
            records, observed = unique_records(shards)
            if len(records) != 548: raise RuntimeError('Expected548 unique images')
            attach_reference(records, args.reference_records)
            write_records(output/'records.jsonl.gz', records)
            energy = {}
            for arm in ARMS:
                rows = [row['arms'][arm] for row in records]
                energy[arm] = dict(native_delta_energy=sum(row['native_energy'] for row in rows),
                    gated_delta_energy=sum(row['gated_energy'] for row in rows),
                    mean_alpha=sum(row['alpha'] for row in rows)/len(rows),
                    mean_c_confidence=sum(row['mean_c_confidence'] for row in rows)/len(rows))
            write_json(output/'summary.json', dict(passed=True, trained=False, precision='FP32_no_autocast',
                base_checkpoint=args.checkpoint, head_checkpoint=args.head_checkpoint,
                reference_records=args.reference_records, images=548, observed_rank_images=observed,
                padding_images_removed=observed-548, native_ungated_metrics=native_metrics, metrics=metrics,
                minus_ungated_metric_points={arm: [100*(a-b) for a, b in zip(metrics[arm], native_metrics)] for arm in ARMS},
                confidence_minus_energy_matched_metric_points=[100*(a-b) for a, b in zip(metrics['confidence'], metrics['energy_matched'])],
                confidence_gate='delta_i * max(sigmoid(selected C logits_i))',
                energy_control='delta_i * sqrt(sum_j s_j^2*||delta_j||^2 / sum_j ||delta_j||^2); zero energy gives0',
                per_image_energy_matched=True, energy_rtol=5e-6, energy_statistics=energy,
                original_head_and_parameters_unchanged=True, c_calls_per_forward=1,
                first_batch_old_head_and_native_delta_exact=True, identity_scope='First batch on each rank',
                ground_truth_used_only_for_analysis=True, fixed_pairs=summarize_pairs(records),
                interpretation='Post-hoc inference diagnosis chosen from prior validation analysis; not independent generalization evidence or a claim to solve difficult queries'))
        torch.distributed.barrier()
    except BaseException as error:
        failed = True
        output.mkdir(parents=True, exist_ok=True)
        write_json(output/f'failure_rank{dist_utils.get_rank()}.json', dict(error=repr(error)))
        raise
    finally:
        if probe is not None: probe.close()
        if failed and torch.distributed.is_initialized(): torch.distributed.destroy_process_group()
        else: dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--head-checkpoint', required=True)
    parser.add_argument('--reference-records', required=True)
    parser.add_argument('--output-dir', required=True)
    run(parser.parse_args())
