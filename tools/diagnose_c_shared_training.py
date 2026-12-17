#!/usr/bin/env python3
"""Read-only local gradient probe of the C/Q shared boundary projection."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_c_reranking_strength import build_model, write_json


def gradient_relation(first, second):
    first, second = first.detach().double(), second.detach().double()
    first_norm, second_norm = first.norm(), second.norm()
    dot = torch.dot(first, second)
    cosine = float(dot / (first_norm * second_norm)) if first_norm > 0 and second_norm > 0 else None
    return dict(dot=float(dot), cosine=cosine,
                first_over_second_norm=float(first_norm / second_norm) if second_norm > 0 else None)


def relationships(gradients):
    total = gradients['final_vfl'] + gradients['final_localization']
    return {
        'pool_vs_final_vfl': gradient_relation(gradients['pool_vfl'], gradients['final_vfl']),
        'pool_vs_final_localization': gradient_relation(gradients['pool_vfl'], gradients['final_localization']),
        'pool_vs_final_total': gradient_relation(gradients['pool_vfl'], total),
        'final_vfl_vs_localization': gradient_relation(gradients['final_vfl'], gradients['final_localization']),
    }


def matching_counts(pool_indices, final_indices, selected, small):
    pool_source, pool_target = [value.cpu() for value in pool_indices[0]]
    final_source, final_target = [value.cpu() for value in final_indices[0]]
    selected = selected.detach().cpu()
    pool_small = small[pool_target]
    retained = torch.isin(pool_source, selected)
    pool_mapping = dict(zip(pool_source.tolist(), pool_target.tolist()))
    counts = dict(pool_positives=len(pool_source), pool_small_positives=int(pool_small.sum()),
                  pool_positives_selected=int(retained.sum()),
                  pool_small_positives_selected=int((pool_small & retained).sum()),
                  final_matched=len(final_source), final_small_matched=int(small[final_target].sum()),
                  final_pool_unmatched=0, final_pool_comparable=0, target_agree=0, target_conflict=0,
                  final_small_pool_comparable=0, final_small_target_agree=0, final_small_target_conflict=0)
    for query_index, target_index in zip(final_source.tolist(), final_target.tolist()):
        pool_index = int(selected[query_index])
        if pool_index not in pool_mapping:
            counts['final_pool_unmatched'] += 1
            continue
        same = pool_mapping[pool_index] == target_index
        counts['final_pool_comparable'] += 1
        counts['target_agree' if same else 'target_conflict'] += 1
        if small[target_index]:
            counts['final_small_pool_comparable'] += 1
            counts['final_small_target_agree' if same else 'final_small_target_conflict'] += 1
    return counts


def prepare_sample(dataset, index, device):
    image, target = dataset.load_item(index)
    small = target['area'].detach().cpu().clone() < 32**2
    labels = target['labels'].clone()
    image, target, _ = dataset._transforms(image, target, dataset)
    if (tuple(image.shape[-2:]) != (640, 640) or not torch.equal(labels, target['labels'])
            or len(target['boxes']) != len(small)):
        raise RuntimeError('Expected fixed640 validation transforms preserving GT order')
    xyxy = target['boxes'].as_subclass(torch.Tensor).float()
    height, width = image.shape[-2:]
    cxcywh = torch.cat(((xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]), dim=-1)
    target['boxes'] = cxcywh / cxcywh.new_tensor([width, height, width, height])
    target = {key: value.to(device) if isinstance(value, torch.Tensor) else value
              for key, value in target.items()}
    return image.unsqueeze(0).to(device), target, small


def summarize(rows, mean_gradients):
    counts = {key: sum(row['matching_counts'][key] for row in rows)
              for key in rows[0]['matching_counts']}
    rates = {}
    for name, numerator, denominator in (
            ('pool_positive_selected_fraction', 'pool_positives_selected', 'pool_positives'),
            ('pool_small_positive_selected_fraction', 'pool_small_positives_selected', 'pool_small_positives'),
            ('pool_positive_small_fraction', 'pool_small_positives', 'pool_positives'),
            ('selected_pool_positive_small_fraction', 'pool_small_positives_selected', 'pool_positives_selected'),
            ('comparable_target_conflict_fraction', 'target_conflict', 'final_pool_comparable'),
            ('small_comparable_target_conflict_fraction', 'final_small_target_conflict', 'final_small_pool_comparable')):
        rates[name] = counts[numerator] / counts[denominator] if counts[denominator] else None
    relation_summary = {}
    for name in rows[0]['gradient_relations']:
        valid = [row['gradient_relations'][name]['cosine'] for row in rows
                 if row['gradient_relations'][name]['cosine'] is not None]
        norm_ratios = [row['gradient_relations'][name]['first_over_second_norm'] for row in rows
                       if row['gradient_relations'][name]['first_over_second_norm'] is not None]
        relation_summary[name] = dict(valid_cosines=len(valid), negative_cosines=sum(value < 0 for value in valid),
            mean_cosine=sum(valid)/len(valid) if valid else None,
            mean_first_over_second_norm=sum(norm_ratios)/len(norm_ratios) if norm_ratios else None,
            mean_dot=sum(row['gradient_relations'][name]['dot'] for row in rows)/len(rows))
    return dict(images=len(rows), gt_count=sum(row['gt_count'] for row in rows),
        small_gt_count=sum(row['small_gt_count'] for row in rows), matching_counts=counts, rates=rates,
        per_image_gradient_relations=relation_summary,
        mean_per_image_gradient_norms={name: sum(row['gradient_norms'][name] for row in rows)/len(rows)
                                       for name in mean_gradients},
        zero_gradient_images={name: sum(row['gradient_norms'][name] == 0 for row in rows)
                              for name in mean_gradients},
        mean_gradient_norms={name: float(value.norm()) for name, value in mean_gradients.items()},
        mean_gradient_relations=relationships(mean_gradients))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from src.misc import dist_utils
    from tools.train_g5_wide_evidence_full120 import wide_training_context, validate_cache_counts

    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected one complete eight-GPU node')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    cfg, model, metadata = build_model(args)
    for key in ('img_folder', 'ann_file'):
        cfg.yaml_cfg['val_dataloader']['dataset'][key] = cfg.yaml_cfg['train_dataloader']['dataset'][key]
    dataset = cfg.val_dataloader.dataset
    chosen_indices = random.Random(0).sample(range(len(dataset)), 32)
    local_indices = chosen_indices[rank::8]
    if len(local_indices) != 4:
        raise RuntimeError('Expected exactly four unique train images per rank')
    model.to(device).eval().requires_grad_(False)
    shared = model.frontend.projection
    shared.requires_grad_(True)
    parameters = tuple(shared.parameters())
    original_projection = {name: parameter.detach().clone() for name, parameter in shared.named_parameters()}
    if len(parameters) != 2 or sum(parameter.requires_grad for parameter in model.parameters()) != 2:
        raise RuntimeError('Only shared boundary projection weight and bias may require gradients')
    criterion = cfg.criterion.to(device).eval().requires_grad_(False)
    if criterion.boxes_weight_format is not None:
        raise ValueError('This probe expects the existing unweighted GIoU loss')
    captured = {}

    def capture(_module, _inputs, output):
        captured['pool'] = output['pool']

    handle = model.frontend.register_forward_hook(capture)
    rows, sums = [], {}
    try:
        with wide_training_context(model, checkpoint_encoding=False) as context:
            for dataset_index in local_indices:
                images, target, small = prepare_sample(dataset, dataset_index, device)
                targets = [target]
                with torch.autocast('cuda', enabled=False), torch.enable_grad():
                    outputs = model(images)
                    pool = captured['pool']
                    pool_outputs = dict(pred_logits=pool['logits'], pred_boxes=pool['boxes'])
                    final_outputs = {name: outputs[name] for name in ('pred_logits', 'pred_boxes')}
                    pool_indices = criterion.matcher(pool_outputs, targets)['indices']
                    final_indices = criterion.matcher(final_outputs, targets)['indices']
                    normalizer = max(len(target['labels']), 1)
                    weights = criterion.weight_dict
                    losses = {
                        'pool_vfl': criterion.loss_labels_vfl(pool_outputs, targets, pool_indices,
                                                              normalizer)['loss_vfl'] * weights['loss_vfl'],
                        'final_vfl': criterion.loss_labels_vfl(final_outputs, targets, final_indices,
                                                               normalizer)['loss_vfl'] * weights['loss_vfl'],
                    }
                    box_losses = criterion.loss_boxes(final_outputs, targets, final_indices, normalizer)
                    losses['final_localization'] = sum(box_losses[name] * weights[name]
                                                       for name in ('loss_bbox', 'loss_giou'))
                    gradients = {}
                    for position, (name, loss) in enumerate(losses.items()):
                        parts = torch.autograd.grad(loss, parameters, retain_graph=position < len(losses)-1,
                                                    allow_unused=False)
                        gradient = torch.cat([part.detach().reshape(-1) for part in parts]).double()
                        if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
                            raise RuntimeError(f'Nonfinite {name} loss or gradient')
                        gradients[name] = gradient
                        sums[name] = sums.get(name, torch.zeros_like(gradient)) + gradient
                row = dict(dataset_index=dataset_index, image_id=int(target['image_id']),
                    gt_count=len(small), small_gt_count=int(small.sum()),
                    losses={name: float(value.detach()) for name, value in losses.items()},
                    gradient_norms={name: float(value.norm()) for name, value in gradients.items()},
                    gradient_relations=relationships(gradients),
                    matching_counts=matching_counts(pool_indices, final_indices, pool['selected_local'][0], small))
                rows.append(row)
                print(json.dumps(dict(rank=rank, image_id=row['image_id'],
                                      gradient_relations=row['gradient_relations'])), flush=True)
                captured.clear()
                del outputs, pool, pool_outputs, final_outputs, losses, box_losses, gradients, images, target
            execution = validate_cache_counts(context.report())
    finally:
        handle.remove()
        captured.clear()
    projection_exact = {name: torch.equal(parameter.detach(), original_projection[name])
                        for name, parameter in shared.named_parameters()}
    if not all(projection_exact.values()) or any(parameter.grad is not None for parameter in parameters):
        raise RuntimeError('Read-only probe must preserve projection parameters and leave .grad unset')
    for value in sums.values():
        torch.distributed.all_reduce(value)
        value.div_(32)
    shards = [None] * 8
    torch.distributed.all_gather_object(shards, dict(rows=rows, execution=execution,
                                                   projection_parameters_exact=projection_exact))
    if rank == 0:
        rows = [row for shard in shards for row in shard['rows']]
        order = {index: position for position, index in enumerate(chosen_indices)}
        rows.sort(key=lambda row: order[row['dataset_index']])
        if len(rows) != 32 or len({row['image_id'] for row in rows}) != 32:
            raise RuntimeError('Expected exactly 32 unique training images without sampler padding')
        with (args.output/'per_image.jsonl').open('w') as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        report = dict(metadata, passed=True, training_steps=0, optimizer_created=False, model_mode='eval',
            batch_norm_updates=False, gradient_parameters=['frontend.projection.weight', 'frontend.projection.bias'],
            seed=0, dataset_indices=chosen_indices, world_size=8, images_per_rank=4, forward_batch_size=1,
            train_images=cfg.yaml_cfg['train_dataloader']['dataset']['img_folder'],
            train_annotations=cfg.yaml_cfg['train_dataloader']['dataset']['ann_file'],
            transforms='Original validation fixed640; pixel xyxy converted explicitly to normalized cxcywh',
            small_definition='Original pre-resize annotation area < 1024',
            loss_normalization='Each image divided by max(number of GT, 1); then equal-image mean gradients',
            scope='Local final-matching gradient probe: pool VFL vs final VFL and L1+GIoU only. '
                  'No auxiliary/DN/FGL losses or union-matched localization; not the full training gradient.',
            loss_weights={name: criterion.weight_dict[name] for name in ('loss_vfl', 'loss_bbox', 'loss_giou')},
            summary=summarize(rows, sums), execution_by_rank=[shard['execution'] for shard in shards],
            projection_parameters_exact_by_rank=[shard['projection_parameters_exact'] for shard in shards])
        write_json(args.output/'report.json', report)
        print(json.dumps(dict(passed=True, report=str(args.output/'report.json'))), flush=True)
    dist_utils.cleanup()


if __name__ == '__main__':
    main()
