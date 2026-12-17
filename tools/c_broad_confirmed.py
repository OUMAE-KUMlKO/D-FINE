"""Fixed-teacher confirmation of broadly proposed candidate representatives."""
import torch
from torch.nn import functional as F

from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy
from tools.c_qualified_missed_ranking import _iou
from tools.diagnose_c_coarse_geometry_transfer import coverage_masks


@torch.no_grad()
def build_broad_confirmed_pairs(original, probe, targets, swaps):
    names = ('batch_indices', 'pos_pool_indices', 'neg_pool_indices', 'pos_labels',
             'gt_indices', 'qualified', 'slots')
    collected = {name:[] for name in names}
    stats = {name:0 for name in ('proposed_pairs', 'proposed_extra', 'own_geometry', 'own_budget',
        'own_confirmed', 'own_confirmed_extra', 'guarded_images', 'guard_rejected_pairs',
        'guard_rejected_extra', 'confirmed_pairs', 'confirmed_extra',
        'coverage_lost_iou05', 'coverage_lost_iou075')}
    for batch, (target, swap) in enumerate(zip(targets, swaps)):
        slots, gt = swap['slots'], swap['gt_indices']
        extra = ~swap['qualified']
        logits, boxes = probe['pred_logits'][batch], probe['pred_boxes'][batch]
        gt_boxes, labels = target['boxes'].to(boxes), target['labels'].to(logits.device)
        top = logits.sigmoid().flatten().topk(min(300, logits.numel())).indices
        class_count = logits.shape[-1]
        capped = torch.zeros_like(top, dtype=torch.bool)
        for label in (top % class_count).unique():
            capped[torch.where(top % class_count == label)[0][:100]] = True
        own_geometry = _iou(boxes[slots], gt_boxes[gt]).diag() >= .5
        own_budget = torch.isin(slots*class_count+labels[gt], top[capped])
        own_confirmed = own_geometry & own_budget
        before = coverage_masks(original['pred_boxes'][batch], original['pred_logits'][batch],
            box_cxcywh_to_xyxy(gt_boxes), labels,
            top_indices=original['pred_logits'][batch].sigmoid().flatten().topk(min(300, logits.numel())).indices
            )['top300_per_class100']
        after = coverage_masks(boxes, logits, box_cxcywh_to_xyxy(gt_boxes), labels,
                               top_indices=top)['top300_per_class100']
        lost = {key:int((before[key]&~after[key]).sum()) for key in ('0.5', '0.75')}
        guard = any(lost.values())
        keep = own_confirmed & (not guard)
        values = dict(batch_indices=torch.full_like(slots, batch), pos_pool_indices=swap['positive_pool'],
            neg_pool_indices=swap['negative_pool'], pos_labels=labels[gt], gt_indices=gt,
            qualified=swap['qualified'], slots=slots)
        for name in names:
            collected[name].append(values[name][keep].detach())
        row = dict(proposed_pairs=len(slots), proposed_extra=int(extra.sum()),
            own_geometry=int(own_geometry.sum()), own_budget=int(own_budget.sum()),
            own_confirmed=int(own_confirmed.sum()), own_confirmed_extra=int((own_confirmed&extra).sum()),
            guarded_images=int(guard), guard_rejected_pairs=int(own_confirmed.sum()) if guard else 0,
            guard_rejected_extra=int((own_confirmed&extra).sum()) if guard else 0,
            confirmed_pairs=int(keep.sum()), confirmed_extra=int((keep&extra).sum()),
            coverage_lost_iou05=lost['0.5'], coverage_lost_iou075=lost['0.75'])
        for name,value in row.items():
            stats[name] += value
    return {name:torch.cat(values) for name,values in collected.items()}, stats


def confirmed_ranking_loss(live_scores, pairs, normalizer):
    """Compare actual scalar selection scores, including originally wrong C classes."""
    if live_scores.ndim != 2:
        raise ValueError('Rank actual scalar selection scores, not GT-class proxy logits')
    if not pairs['batch_indices'].numel():
        return live_scores.sum()*0
    batch = pairs['batch_indices']
    positive = live_scores[batch, pairs['pos_pool_indices']]
    negative = live_scores[batch, pairs['neg_pool_indices']]
    denominator = torch.as_tensor(normalizer, dtype=live_scores.dtype,
                                  device=live_scores.device).detach().clamp_min(1)
    return F.softplus(negative-positive).sum()/denominator
