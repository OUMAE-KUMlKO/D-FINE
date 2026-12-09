#!/usr/bin/env python3
"""Bounded offline reconstruction probe using the retained frozen prediction heads."""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.query_boundary_content import BoundaryContentReconstruction, matched_evidence_permutation


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_rows(root, split):
    unique = {}
    for rank in range(8):
        for row in torch.load(root/f'cache_{split}_rank{rank}.pt', map_location='cpu', weights_only=False):
            unique.setdefault(row['image_id'], row)
    return [unique[key] for key in sorted(unique)]


def assemble(rows, device):
    parts, reports = {}, []
    for image_index, row in enumerate(rows):
        qi, gi = row['query_indices'].long(), row['gt_indices'].long()
        permutation, report = matched_evidence_permutation(
            row['coarse_boxes'], row['coarse_logits'].sigmoid().amax(-1), seed=17+image_index)
        reports.append(report)
        values = {key: row[key][qi] for key in ('q', 'content', 'evidence', 'reference_logits')}
        values.update(permuted=row['evidence'][permutation[qi]],
                      target_boxes=row['target_boxes'][gi], labels=row['target_labels'][gi],
                      area=row['target_area'][gi], coarse_iou=row['coarse_iou'],
                      image_index=torch.full((len(qi),), image_index, dtype=torch.long),
                      original_scale=row['orig_size'].float().repeat(2)[None].expand(len(qi), 4))
        for key, value in values.items():
            parts.setdefault(key, []).append(value)
    data = {key: torch.cat(values).to(device) for key, values in parts.items()}
    return data, dict(images=len(rows), pairs=len(data['q']),
        queries=sum(r['query_count'] for r in reports),
        permuted_queries=sum(r['changed_count'] for r in reports),
        changed_fraction=sum(r['changed_count'] for r in reports)/sum(r['query_count'] for r in reports),
        mean_confidence_difference=float(np.mean([r['mean_confidence_difference'] for r in reports])),
        mean_log2_size_difference=float(np.mean([r['mean_log2_size_difference'] for r in reports])),
        max_confidence_difference=max(r['max_confidence_difference'] for r in reports),
        max_log2_size_difference=max(r['max_log2_size_difference'] for r in reports))


def xyxy(boxes):
    return torch.cat((boxes[..., :2]-boxes[..., 2:]/2, boxes[..., :2]+boxes[..., 2:]/2), -1)


def paired_overlap(prediction, target):
    a, b = xyxy(prediction), xyxy(target)
    intersection = (torch.minimum(a[:, 2:], b[:, 2:])-torch.maximum(a[:, :2], b[:, :2])).clamp_min(0).prod(-1)
    union = prediction[:, 2:].prod(-1)+target[:, 2:].prod(-1)-intersection
    iou = intersection/union.clamp_min(1e-12)
    enclosure = (torch.maximum(a[:, 2:], b[:, 2:])-torch.minimum(a[:, :2], b[:, :2])).clamp_min(0).prod(-1)
    return iou, iou-(enclosure-union)/enclosure.clamp_min(1e-12)


def evidence_for(data, indices, condition, mean):
    if condition == 'mean':
        return mean.expand(len(indices), -1)
    return data['permuted' if condition == 'permuted' else 'evidence'][indices]


@torch.no_grad()
def evaluate(head, condition, data, mean, score, bbox):
    result = {}
    for indices in torch.arange(len(data['q']), device=data['q'].device).split(2048):
        q = data['q'][indices]
        updated = q if head is None else head(q, data['content'][indices], evidence_for(data, indices, condition, mean))
        logits = score(updated)
        boxes = (bbox(updated)+data['reference_logits'][indices]).sigmoid()
        labels = data['labels'][indices]
        gt_logits = logits.gather(1, labels[:, None]).squeeze(1)
        other = logits.clone().scatter_(1, labels[:, None], -torch.inf).amax(-1)
        iou, _ = paired_overlap(boxes, data['target_boxes'][indices])
        metrics = dict(class_accuracy_percent=logits.argmax(-1).eq(labels).float()*100,
            gt_probability=gt_logits.sigmoid(), class_margin=gt_logits-other, pre_box_iou=iou,
            edge_error_px=((xyxy(boxes)-xyxy(data['target_boxes'][indices])).abs()*data['original_scale'][indices]).mean(-1),
            relative_query_change=(updated-q).norm(dim=-1)/q.norm(dim=-1).clamp_min(1e-12),
            class_ce=F.cross_entropy(logits, labels, reduction='none'))
        for key, value in metrics.items():
            result.setdefault(key, []).append(value.cpu())
    return {key: torch.cat(value) for key, value in result.items()}


def groups(data):
    small, iou = data['area'].cpu() < 1024, data['coarse_iou'].cpu()
    return dict(all=torch.ones_like(small), small=small, small_weak=small & (iou < .5),
                small_good=small & (iou >= .5), small_high=small & (iou >= .75))


def summarize(metrics, masks):
    return {name: dict(count=int(mask.sum()), **{
        key: float(value[mask].mean()) if mask.any() else None for key, value in metrics.items()})
        for name, mask in masks.items()}


def compare(left, right, data, masks):
    image_index = data['image_index'].cpu().numpy()
    nimages = int(image_index.max())+1
    # Resample images, preserving all matched-query dependencies within an image.
    draws = np.random.default_rng(0).integers(nimages, size=(1000, nimages))
    output = {}
    for group, mask_tensor in masks.items():
        mask = mask_tensor.numpy()
        if not mask.any():
            continue
        counts = np.bincount(image_index[mask], minlength=nimages)
        denominators = counts[draws].sum(1)
        values = {}
        for metric in ('class_accuracy_percent', 'class_margin', 'pre_box_iou', 'edge_error_px', 'relative_query_change'):
            delta = (left[metric]-right[metric]).numpy()
            sums = np.bincount(image_index[mask], weights=delta[mask], minlength=nimages)
            boot = sums[draws].sum(1)/np.maximum(denominators, 1)
            values[metric] = dict(delta=float(delta[mask].mean()),
                image_bootstrap_95=np.quantile(boot[denominators > 0], [.025, .975]).tolist())
        output[group] = values
    return output


def run(args):
    if not 1 <= args.steps <= 200:
        raise ValueError('This short probe permits at most 200 updates per condition')
    torch.set_num_threads(4)
    torch.manual_seed(0)
    device = torch.device('cuda:0')
    root = Path(args.output_dir).resolve()
    report = json.loads((root/'capture_report.json').read_text())
    if not report['passed']:
        raise ValueError('Original frozen-model capture must pass first')
    train_rows, val_rows = load_rows(root, 'train'), load_rows(root, 'val')
    if len(train_rows) != 256 or len(val_rows) != 548:
        raise ValueError('Expected 256 training images and 548 held-out images')
    if {r['image_name'] for r in train_rows} & {r['image_name'] for r in val_rows}:
        raise ValueError('Training and validation image overlap')
    mean = torch.cat([row['evidence'] for row in train_rows]).mean(0, keepdim=True).to(device)
    train, train_shuffle = assemble(train_rows, device)
    val, val_shuffle = assemble(val_rows, device)
    del train_rows, val_rows
    sys.path.insert(0, str(Path(args.frozen_source).resolve()))
    from src.zoo.dfine.dfine_decoder import MLP
    state = torch.load(root/'readout.pt', map_location='cpu', weights_only=False)
    score = nn.Linear(256, 10).to(device)
    bbox = MLP(256, 256, 4, 3).to(device)
    score.load_state_dict(state['score_head'], strict=True)
    bbox.load_state_dict(state['bbox_head'], strict=True)
    score.eval().requires_grad_(False)
    bbox.eval().requires_grad_(False)
    torch.manual_seed(0)
    initial = BoundaryContentReconstruction().to(device)
    masks, train_masks = groups(val), groups(train)
    val_metrics = dict(baseline=evaluate(None, 'correct', val, mean, score, bbox))
    train_results = dict(baseline=summarize(evaluate(None, 'correct', train, mean, score, bbox), train_masks))
    histories, states, identity = {}, {}, {}
    for condition in ('correct', 'mean', 'permuted'):
        head = copy.deepcopy(initial)
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(0)
        indices = torch.arange(min(1024, len(train['q'])), device=device)
        with torch.no_grad():
            identity[condition] = bool(torch.equal(train['q'][indices],
                head(train['q'][indices], train['content'][indices], evidence_for(train, indices, condition, mean))))
        if not identity[condition]:
            raise ValueError('Zero-initialized reconstruction changed original q')
        history = []
        for step in range(args.steps):
            indices = torch.randint(len(train['q']), (1024,), generator=generator).to(device)
            updated = head(train['q'][indices], train['content'][indices], evidence_for(train, indices, condition, mean))
            logits = score(updated)
            boxes = (bbox(updated)+train['reference_logits'][indices]).sigmoid()
            ce = F.cross_entropy(logits, train['labels'][indices])
            l1 = (boxes-train['target_boxes'][indices]).abs().sum(-1).mean()
            _, giou = paired_overlap(boxes, train['target_boxes'][indices])
            loss = ce+5*l1+2*(1-giou).mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite offline loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if step == 0 or (step+1) % 25 == 0:
                row = dict(condition=condition, step=step+1, loss=float(loss.detach()),
                    class_ce=float(ce.detach()), l1=float(l1.detach()), giou_loss=float((1-giou).mean().detach()),
                    gradient_norm=float(grad_norm))
                history.append(row)
                print(json.dumps(row), flush=True)
        histories[condition] = history
        head.eval()
        val_metrics[condition] = evaluate(head, condition, val, mean, score, bbox)
        train_results[condition] = summarize(evaluate(head, condition, train, mean, score, bbox), train_masks)
        if condition == 'correct':
            for intervention in ('mean', 'permuted'):
                val_metrics['correct_with_'+intervention] = evaluate(head, intervention, val, mean, score, bbox)
        states[condition] = {key: value.detach().cpu() for key, value in head.state_dict().items()}
    pairs = [('correct', 'baseline'), ('mean', 'baseline'), ('permuted', 'baseline'),
             ('correct', 'mean'), ('correct', 'permuted'),
             ('correct', 'correct_with_mean'), ('correct', 'correct_with_permuted')]
    comparisons = {f'{left}_minus_{right}': compare(val_metrics[left], val_metrics[right], val, masks)
                   for left, right in pairs}
    summary = dict(status='completed', detector_trained=False, diagnostic_head_trained=True,
        parameters=sum(parameter.numel() for parameter in initial.parameters()), seed=0,
        steps_per_condition=args.steps, zero_initialization_exact=identity,
        train_images=256, held_out_images=548, train_pairs=len(train['q']), val_pairs=len(val['q']),
        mean_from_training_only=True, shuffle=dict(train=train_shuffle, val=val_shuffle),
        validation={name: summarize(metrics, masks) for name, metrics in val_metrics.items()},
        training=train_results, comparisons=comparisons, history=histories,
        interpretation='Fixed-coarse-pair frozen pre-G5 prediction-head readout, not detector AP; no downstream G5/decoder adaptation or inference test')
    write_json(root/'summary.json', summary)
    torch.save(dict(states=states, training_mean_evidence=mean.cpu()), root/'probe_heads.pt')
    torch.save(dict(metrics=val_metrics, masks=masks, image_index=val['image_index'].cpu()), root/'val_pair_metrics.pt')
    manifest = json.loads((root/'manifest.json').read_text())
    manifest.update(status='completed', steps_per_condition=args.steps, detector_trained=False)
    write_json(root/'manifest.json', manifest)
    print(json.dumps(dict(phase='completed', output=str(root))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-source', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--steps', type=int, default=200)
    run(parser.parse_args())
