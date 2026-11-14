"""GT-only query-index replay from commit 413c0a9, tools/gt_query_selection.py.

The candidate pool is supplied by the caller with native Top300 first. GT only
chooses indices; this module never changes candidate features or reference boxes.
The exchange algorithm is copied unchanged from the reference. Geometry-only and
class-aware selection differ solely by the class-match gate on the IoU matrix.
"""

import numpy as np
import torch


def exchange_plans(quality, count, budgets=(10, 20, 40)):
    """Reference greedy exchanges maximizing sum_g max_selected quality_ig.

    Only native slots may be removed. Added candidates cannot be removed or
    re-enter, and equal gains remove the later native slot first. This is a
    constrained greedy diagnostic, not a global optimum or an AP upper bound.
    """
    q = np.asarray(quality, dtype=np.float64)
    selected = np.arange(count)
    available = np.ones(len(q), dtype=bool)
    available[:count] = False
    snapshots, trace = {}, []
    for step in range(1, max(budgets) + 1):
        drops = np.flatnonzero(selected < count)
        adds = np.flatnonzero(available)
        if not q.shape[1] or not len(drops) or not len(adds):
            break
        current = q[selected]
        winner = current.argmax(0)
        best = current[winner, np.arange(q.shape[1])]
        second = np.partition(current, -2, axis=0)[-2] if count > 1 else np.zeros_like(best)
        gain = np.maximum(q[adds] - best, 0).sum(1)
        # Account for the added candidate recovering a removed GT's best value.
        losses = np.zeros((count, len(adds)), dtype=np.float64)
        np.add.at(losses, winner, np.maximum(best - np.maximum(second, q[adds]), 0).T)
        delta = gain[None] - losses[drops]
        maximum = delta.max()
        if maximum <= 1e-9:
            break
        # For identical gains, preserve the higher-ranked native query.
        flat = np.argmax(delta[::-1])
        row, column = np.unravel_index(flat, delta.shape)
        slot, added = drops[::-1][row], adds[column]
        removed = int(selected[slot])
        selected[slot] = added
        available[added] = False
        trace.append(dict(step=step, removed=removed, added=int(added), gain=float(maximum)))
        if step in budgets:
            snapshots[step] = selected.copy()
    for budget in budgets:
        if budget not in snapshots:
            snapshots[budget] = selected.copy()
    return snapshots, trace


@torch.no_grad()
def select_gt_indices(boxes, logits, gt_boxes, gt_labels, *, class_aware,
                      num_queries=300, max_exchanges=40):
    """Select one image's local pool indices, returned on ``boxes.device``.

    Boxes are normalized cxcywh with shapes [M,4] and [G,4]; logits are [M,C]
    and labels are [G]. The first ``num_queries`` candidates are native TopK.
    Quality is IoU, optionally gated by predicted-class/GT-class equality. The
    utility is 1[quality>=.5] + (.01/max(1,G))*quality, exactly as in 413c0a9.

    Import box_ops only when called so an evaluation driver can first load its
    frozen src tree. No workspace src import occurs merely by importing this
    module, and the caller's original box_iou implementation is used unchanged.
    """
    if boxes.ndim != 2 or boxes.shape[-1] != 4 or gt_boxes.ndim != 2 or gt_boxes.shape[-1] != 4:
        raise ValueError("Expected boxes[M,4] and gt_boxes[G,4]")
    if logits.ndim != 2 or logits.shape[0] != len(boxes):
        raise ValueError("Expected logits[M,C] matching the candidate pool")
    if not 0 < num_queries <= len(boxes) or max_exchanges < 0:
        raise ValueError("Invalid query count or exchange budget")
    if class_aware and (gt_labels.ndim != 1 or len(gt_labels) != len(gt_boxes)):
        raise ValueError("Expected one GT class per GT box")
    if len(gt_boxes) == 0 or max_exchanges == 0 or len(boxes) == num_queries:
        return torch.arange(num_queries, device=boxes.device)

    from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy, box_iou

    gt = gt_boxes.to(device=boxes.device, dtype=torch.float32)
    iou = box_iou(box_cxcywh_to_xyxy(boxes.float()), box_cxcywh_to_xyxy(gt))[0]
    quality = iou
    if class_aware:
        matches = (logits.argmax(-1).to(boxes.device)[:, None]
                   == gt_labels.to(boxes.device)[None])
        quality = quality * matches
    quality = quality.cpu().numpy()
    utility = (quality >= .5).astype(float) + .01 / max(1, len(gt)) * quality
    plans, _ = exchange_plans(utility, num_queries, (max_exchanges,))
    return torch.as_tensor(plans[max_exchanges], device=boxes.device, dtype=torch.long)
