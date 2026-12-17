"""Single-pair training probes with own-query success and no old-GT coverage loss."""

import torch

from tools.c_independent_missed_ranking import build_independent_missed_pairs
from tools.c_qualified_missed_ranking import _final_coverage, _iou
from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext


@torch.no_grad()
def plan_single_probe(pool, original_output, targets, indices):
    qualified = build_independent_missed_pairs(pool, original_output, targets, indices)
    selected = pool['selected_local'].detach().clone()
    result = {key: [] for key in (*qualified, 'probe_slots', 'gt_indices')}
    for batch in range(len(targets)):
        candidates = torch.where(qualified['batch_indices'] == batch)[0]
        if not candidates.numel():
            continue
        positives = qualified['pos_pool_indices'][candidates]
        chosen = candidates[pool['selection_scores'][batch, positives].detach().argmax()]
        positive = qualified['pos_pool_indices'][chosen]
        negative = qualified['neg_pool_indices'][chosen]
        slot = torch.where(selected[batch] == negative)[0]
        source, destination = (value.detach().to(selected.device) for value in indices[batch])
        gt = destination[source == positive]
        if slot.numel() != 1 or gt.numel() != 1:
            raise RuntimeError('Each probe requires one selected negative slot and one original matched GT')
        selected[batch, slot] = positive
        for key in qualified:
            result[key].append(qualified[key][chosen].reshape(1))
        result['probe_slots'].append(slot)
        result['gt_indices'].append(gt)
    return selected, {key: torch.cat(value) if value else selected.new_empty(0)
                      for key, value in result.items()}


@torch.no_grad()
def confirm_probe_pairs(original_output, probe_output, targets, pairs):
    """Compare two forwards before any update; another query cannot confirm a probe."""
    count = len(pairs['batch_indices'])
    stats = dict(proposed_pairs=count, own_geometry_pass=0, own_budget_pass=0, own_detection_pass=0,
                 images_with_old_gt_loss=0, old_gt_lost=0, own_pass_but_old_loss=0, confirmed_pairs=0)
    keep = torch.zeros(count, dtype=torch.bool, device=pairs['batch_indices'].device)
    for index in range(count):
        batch = int(pairs['batch_indices'][index])
        slot, gt = pairs['probe_slots'][index], pairs['gt_indices'][index]
        target = targets[batch]
        old_covered, _ = _final_coverage(original_output['pred_boxes'][batch].detach(),
            original_output['pred_logits'][batch].detach(), target['boxes'].detach(), target['labels'].detach())
        boxes, logits = probe_output['pred_boxes'][batch].detach(), probe_output['pred_logits'][batch].detach()
        new_covered, _ = _final_coverage(boxes, logits, target['boxes'].detach(), target['labels'].detach())
        lost = int((old_covered & ~new_covered).sum())
        own_iou = _iou(boxes[slot].reshape(1, 4), target['boxes'][gt].detach().reshape(1, 4))[0, 0]
        geometry_pass = bool(own_iou >= .5)
        classes = logits.shape[-1]
        top = logits.sigmoid().flatten().topk(min(300, logits.numel())).indices
        label = pairs['pos_labels'][index]
        class_positions = torch.where(top % classes == label)[0][:100]
        budget_pass = bool((top[class_positions] == slot * classes + label).any())
        own_pass = geometry_pass and budget_pass
        keep[index] = own_pass and lost == 0
        stats['own_geometry_pass'] += int(geometry_pass)
        stats['own_budget_pass'] += int(budget_pass)
        stats['own_detection_pass'] += int(own_pass)
        stats['images_with_old_gt_loss'] += int(lost > 0)
        stats['old_gt_lost'] += lost
        stats['own_pass_but_old_loss'] += int(own_pass and lost > 0)
        stats['confirmed_pairs'] += int(own_pass and lost == 0)
    return {key: value.detach()[keep] for key, value in pairs.items()}, stats
