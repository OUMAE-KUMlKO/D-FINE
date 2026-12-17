#!/usr/bin/env python3
"""Compare actual VFL targets from original-score and C-score pool matching."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_c_reranking_strength import build_model, write_json, add_counts
from tools.diagnose_c_shared_training import prepare_sample, gradient_relation
from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy, box_iou


def targets_for_matching(boxes, target, indices):
    source, destination = [item.to(boxes.device) for item in indices[0]]
    qualities = box_iou(box_cxcywh_to_xyxy(boxes[source]),
                       box_cxcywh_to_xyxy(target['boxes'][destination]))[0].diag()
    labels = torch.full((len(boxes),), -1, device=boxes.device, dtype=torch.long)
    quality = boxes.new_zeros(len(boxes))
    labels[source] = target['labels'][destination]
    quality[source] = qualities
    by_gt = torch.full((len(target['labels']),), -1, device=boxes.device, dtype=torch.long)
    gt_iou = boxes.new_zeros(len(target['labels']))
    by_gt[destination] = source
    gt_iou[destination] = qualities
    return labels, quality, by_gt, gt_iou


def matching_statistics(boxes, target, small, corrected, native):
    old_labels, old_quality, old_gt, old_iou = targets_for_matching(boxes, target, corrected)
    labels, quality, own_gt, own_iou = targets_for_matching(boxes, target, native)
    small = small.to(boxes.device)
    valid = (old_gt >= 0) & (own_gt >= 0)
    changed = valid & (old_gt != own_gt)
    union = (labels >= 0) | (old_labels >= 0)
    label_changed = union & (labels != old_labels)
    quality_changed = union & (quality-old_quality).abs().gt(1e-6)
    result = dict(images=1, gt_count=len(small), small_gt_count=int(small.sum()),
        comparable_gt=int(valid.sum()), changed_gt=int(changed.sum()),
        changed_small_gt=int((changed & small).sum()),
        target_candidate_union=int(union.sum()), changed_label_candidates=int(label_changed.sum()),
        changed_quality_candidates=int(quality_changed.sum()),
        any_target_changed_candidates=int((label_changed | quality_changed).sum()),
        quality_l1=float((quality-old_quality).abs().sum()))
    for name, ids, ious in (('corrected', old_gt, old_iou), ('independent', own_gt, own_iou)):
        result[name] = {}
        for group, mask in (('all', valid), ('small', valid & small),
                            ('changed', changed), ('changed_small', changed & small)):
            result[name][group] = dict(count=int(mask.sum()), iou_sum=float(ious[mask].sum()),
                                      in_native300=int(((ids >= 0) & (ids < 300) & mask).sum()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    from src.misc import dist_utils
    from tools.train_g5_wide_evidence_full120 import wide_training_context
    if args.device == 'cuda':
        dist_utils.setup_distributed(seed=0)
    else:
        torch.set_num_threads(4)
        dist_utils.setup_seed(0)
    if args.device == 'cuda' and dist_utils.get_world_size() != 8:
        raise ValueError('Expected one full eight-GPU node')
    rank = dist_utils.get_rank()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    device = (torch.device('cuda', int(os.environ['LOCAL_RANK']))
              if args.device == 'cuda' else torch.device('cpu'))
    cfg, model, metadata = build_model(args)
    model.to(device).eval().requires_grad_(False)
    head = model.decoder.enc_score_head
    head.requires_grad_(True)
    parameters = tuple(head.parameters())
    before = [parameter.detach().clone() for parameter in parameters]
    for key in ('img_folder', 'ann_file'):
        cfg.yaml_cfg['val_dataloader']['dataset'][key] = cfg.yaml_cfg['train_dataloader']['dataset'][key]
    dataset = cfg.val_dataloader.dataset
    chosen = random.Random(0).sample(range(len(dataset)), 32)
    criterion = cfg.criterion.to(device).eval()
    captured = {}
    def capture(module, inputs, output):
        captured['pool'] = output['pool']
    handle = model.frontend.register_forward_hook(capture)
    rows = []
    try:
        with wide_training_context(model, checkpoint_encoding=False):
            for index in chosen[rank::dist_utils.get_world_size()]:
                images, target, small = prepare_sample(dataset, index, device)
                with torch.autocast(device.type, enabled=False), torch.enable_grad():
                    model(images)
                    pool = captured['pool']
                    corrected_outputs = dict(pred_logits=pool['logits'], pred_boxes=pool['boxes'])
                    base_outputs = dict(pred_logits=pool['base_logits'], pred_boxes=pool['boxes'])
                    corrected = criterion.matcher(corrected_outputs, [target])['indices']
                    native = criterion.matcher(base_outputs, [target])['indices']
                    normalizer = max(len(small), 1)
                    losses = {
                        'corrected': criterion.loss_labels_vfl(corrected_outputs, [target], corrected, normalizer)['loss_vfl'],
                        'shared_base': criterion.loss_labels_vfl(base_outputs, [target], corrected, normalizer)['loss_vfl'],
                        'independent_base': criterion.loss_labels_vfl(base_outputs, [target], native, normalizer)['loss_vfl'],
                    }
                    gradients = {}
                    for position, (name, loss) in enumerate(losses.items()):
                        values = torch.autograd.grad(loss, parameters, retain_graph=position < 2)
                        gradient = torch.cat([value.detach().flatten() for value in values]).double()
                        if not bool(torch.isfinite(gradient).all()) or not bool(torch.isfinite(loss)):
                            raise RuntimeError('Nonfinite classifier loss or gradient')
                        gradients[name] = gradient
                    change = (gradients['independent_base']-gradients['shared_base']).norm()
                    scale = gradients['shared_base'].norm()
                    if scale <= 0:
                        raise RuntimeError('The base-score gradient must be measurable')
                    row = dict(image_id=int(target['image_id']), dataset_index=index,
                        counts=matching_statistics(pool['boxes'][0], target, small, corrected, native),
                        losses={name:float(value.detach()) for name,value in losses.items()},
                        gradients=dict(shared_vs_independent=gradient_relation(
                            gradients['shared_base'], gradients['independent_base']),
                            corrected_vs_shared=gradient_relation(gradients['corrected'], gradients['shared_base']),
                            corrected_vs_independent=gradient_relation(gradients['corrected'], gradients['independent_base']),
                            relative_base_gradient_change=float(change/scale)))
                    rows.append(row)
                    if args.device == 'cpu' and len(rows) % 8 == 0:
                        print(json.dumps(dict(images=len(rows), device='cpu')), flush=True)
                captured.clear()
                del pool, corrected_outputs, base_outputs, losses, gradients, images, target
    finally:
        handle.remove()
        captured.clear()
    if not all(torch.equal(parameter, value) for parameter,value in zip(parameters,before)):
        raise RuntimeError('Classifier parameters changed in a read-only probe')
    if any(parameter.grad is not None for parameter in parameters):
        raise RuntimeError('autograd.grad must leave parameter .grad unset')
    shards = dist_utils.all_gather(rows)
    if rank == 0:
        rows = [row for shard in shards for row in shard]
        if len(rows) != 32 or len({row['image_id'] for row in rows}) != 32:
            raise RuntimeError('Expected exactly 32 unique training images')
        counts = {}
        for row in rows:
            counts = add_counts(counts, row['counts'])
        relations = {}
        for key in ('shared_vs_independent', 'corrected_vs_shared', 'corrected_vs_independent'):
            values = [row['gradients'][key]['cosine'] for row in rows]
            relations[key] = dict(mean_cosine=sum(values)/len(values), negative_cosines=sum(v < 0 for v in values))
        summary = dict(counts=counts, gradient_relations=relations,
            mean_relative_base_gradient_change=sum(row['gradients']['relative_base_gradient_change'] for row in rows)/len(rows),
            mean_losses={key:sum(row['losses'][key] for row in rows)/len(rows) for key in rows[0]['losses']})
        report = dict(metadata, passed=True, training_steps=0, model_mode='eval', classifier_parameters_unchanged=True,
            device=str(device), world_size=dist_utils.get_world_size(),
            seed=0, training_image_indices=chosen, summary=summary, per_image=rows,
            scope='32 fixed training images, same as 24637. Only enc_score_head gradients; no optimizer or BN update. '
                  'Independent matching is still over the 1200 pool, not native Top300 supervision.')
        write_json(args.output/'report.json', report)
        print(json.dumps(summary), flush=True)
    if torch.distributed.is_initialized():
        dist_utils.cleanup()


if __name__ == '__main__':
    main()
