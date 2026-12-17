"""Additive, class-agnostic candidate coverage counts for C reranking probes."""

import torch


@torch.no_grad()
def summarize_selection(pool_boxes_xyxy, selected_indices, gt_boxes_xyxy, gt_small):
    """Summarize one image without retaining per-GT or candidate tensors.

    Inputs are normalized xyxy boxes. The pool's first Q entries are native
    Top-Q candidates, where Q is the common selection size (300 in evaluation).
    ``gt_small`` must use original annotation areas, not resized box areas.
    Every numeric leaf is additive across images; divide ``max_iou_sum`` by
    ``gt_count`` only after aggregation. Coverage counts each GT once but is
    not one-to-one matching: one candidate may geometrically cover two GTs.
    """
    pool_boxes = pool_boxes_xyxy.detach().to(device='cpu', dtype=torch.float64)
    gt_boxes = gt_boxes_xyxy.detach().to(device='cpu', dtype=torch.float64)
    small = gt_small.detach().to(device='cpu', dtype=torch.bool)
    selected = {label: ids.detach().to(device='cpu', dtype=torch.long)
                for label, ids in selected_indices.items()}
    query_count = selected['0'].numel()
    groups = {'all': torch.ones(len(gt_boxes), dtype=torch.bool), 'small': small}

    lower = torch.maximum(pool_boxes[:, None, :2], gt_boxes[None, :, :2])
    upper = torch.minimum(pool_boxes[:, None, 2:], gt_boxes[None, :, 2:])
    intersection = (upper - lower).clamp_min(0).prod(-1)
    pool_area = (pool_boxes[:, 2:] - pool_boxes[:, :2]).clamp_min(0).prod(-1)
    gt_area = (gt_boxes[:, 2:] - gt_boxes[:, :2]).clamp_min(0).prod(-1)
    union = pool_area[:, None] + gt_area[None, :] - intersection
    iou = intersection / union.clamp_min(torch.finfo(torch.float64).tiny)
    maxima = {'pool': iou.amax(0)}
    maxima.update({label: iou[ids].amax(0) for label, ids in selected.items()})
    thresholds = {'0.3': .3, '0.5': .5}
    covered = {label: {threshold: values >= value for threshold, value in thresholds.items()}
               for label, values in maxima.items()}

    def counts(mask):
        return {group: int((mask & subset).sum()) for group, subset in groups.items()}

    def coverage(label):
        return {'max_iou_sum': {group: float(maxima[label][subset].sum())
                                for group, subset in groups.items()},
                'covered': {threshold: counts(mask)
                            for threshold, mask in covered[label].items()}}

    selections = {}
    for label, ids in selected.items():
        retained = int((ids < query_count).sum())
        selections[label] = dict(coverage(label), selected_count=ids.numel(),
                                 retained_native=retained, replaced_native=query_count - retained)

    comparisons = {}
    for label in selected:
        comparisons[label] = {}
        for reference in ('0', '1'):
            by_threshold = {}
            for threshold in thresholds:
                current, baseline = covered[label][threshold], covered[reference][threshold]
                masks = {'gained': current & ~baseline, 'lost': baseline & ~current,
                         'shared': current & baseline, 'neither': ~(current | baseline)}
                by_threshold[threshold] = {
                    group: {name: int((mask & subset).sum()) for name, mask in masks.items()}
                    for group, subset in groups.items()}
            comparisons[label]['vs_' + reference] = by_threshold

    return {'images': 1, 'gt_count': {group: int(subset.sum()) for group, subset in groups.items()},
            'pool_count': len(pool_boxes), 'pool': coverage('pool'),
            'selections': selections, 'comparisons': comparisons}
