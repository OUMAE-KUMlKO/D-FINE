"""Geometry of fixed initial-query/GT pairs, measured in original image pixels."""
import torch


EDGE_ORDER = ('left', 'top', 'right', 'bottom')
IOU_EPS = 1e-6
EDGE_EPS_PX = 1e-3


def _plain(tensor):
    return tensor.as_subclass(torch.Tensor)


def _xyxy(cxcywh):
    center, size = cxcywh[..., :2], cxcywh[..., 2:]
    return torch.cat((center - size / 2, center + size / 2), dim=-1)


def selected_predictions(frontend_output):
    """Align the 1200-pool logits with the already gathered 300 coarse boxes."""
    logits = frontend_output['enc_logits']
    selected = frontend_output['pool']['selected_local']
    return dict(pred_boxes=frontend_output['boxes_unact'].detach().sigmoid(),
                pred_logits=logits.gather(1, selected[..., None].expand(
                    -1, -1, logits.shape[-1])).detach())


def normalized_target(target, input_size_hw):
    """Convert resized pixel XYXY targets to normalized CXCYWH for matching."""
    boxes = _plain(target['boxes'])
    height, width = input_size_hw
    xyxy = boxes / boxes.new_tensor((width, height, width, height))
    return dict(boxes=torch.cat(((xyxy[:, :2] + xyxy[:, 2:]) / 2,
                                 xyxy[:, 2:] - xyxy[:, :2]), dim=-1),
                labels=target['labels'])


def _cpu_double(tensor):
    return _plain(tensor).detach().to(device='cpu', dtype=torch.float64)


def _size_masks(areas):
    return dict(small=areas < 32**2, medium=(areas >= 32**2) & (areas < 96**2),
                large=areas >= 96**2)


def _paired_iou(boxes, targets):
    intersection = (torch.minimum(boxes[:, 2:], targets[:, 2:]) -
                    torch.maximum(boxes[:, :2], targets[:, :2])).clamp_min(0).prod(-1)
    area = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0).prod(-1)
    target_area = (targets[:, 2:] - targets[:, :2]).clamp_min(0).prod(-1)
    return intersection / (area + target_area - intersection).clamp_min(1e-12)


def image_geometry_record(image_id, target, input_size_hw, coarse_boxes, off_boxes,
                          on_boxes, indices):
    """Measure only the supplied assignment; final predictions cannot rematch it."""
    query_indices, gt_indices = [value.detach().to(device='cpu', dtype=torch.long)
                                 for value in indices]
    gt_normalized = _cpu_double(normalized_target(target, input_size_hw)['boxes'])
    # Dataset orig_size is [width, height], unlike input_size_hw.
    original_scale = _cpu_double(target['orig_size']).repeat(2)
    gt_pixels = _xyxy(gt_normalized[gt_indices]) * original_scale
    areas = _cpu_double(target['area'])
    predicted = [_xyxy(_cpu_double(boxes)[query_indices]) * original_scale
                 for boxes in (coarse_boxes, off_boxes, on_boxes)]
    coarse_iou, off_iou, on_iou = [_paired_iou(boxes, gt_pixels) for boxes in predicted]
    return dict(image_id=int(image_id), total_gt=len(areas),
                gt_size_counts={name: int(mask.sum()) for name, mask in _size_masks(areas).items()},
                query_indices=query_indices.tolist(), gt_indices=gt_indices.tolist(),
                matched_gt_area=areas[gt_indices].tolist(), coarse_iou=coarse_iou.tolist(),
                off_iou=off_iou.tolist(), on_iou=on_iou.tolist(),
                off_edge_abs_px=(predicted[1] - gt_pixels).abs().tolist(),
                on_edge_abs_px=(predicted[2] - gt_pixels).abs().tolist())


def _distribution(values):
    if not values.numel():
        return dict(mean=None, median=None, p90=None)
    return dict(mean=values.mean().item(), median=values.quantile(.5).item(),
                p90=values.quantile(.9).item())


def _percent(count, denominator):
    return 100 * count / denominator if denominator else None


def _change_rates(delta, tolerance, increase_is_good=True):
    signed = delta if increase_is_good else -delta
    improved = int((signed > tolerance).sum())
    degraded = int((signed < -tolerance).sum())
    unchanged = len(delta) - improved - degraded
    return dict(denominator=len(delta), tolerance=tolerance,
                improved_count=improved, improved_percent=_percent(improved, len(delta)),
                degraded_count=degraded, degraded_percent=_percent(degraded, len(delta)),
                unchanged_count=unchanged, unchanged_percent=_percent(unchanged, len(delta)))


def _summarize_pairs(values, mask, total_gt):
    coarse, off, on = [values[key][mask] for key in ('coarse_iou', 'off_iou', 'on_iou')]
    off_edges, on_edges = [values[key][mask] for key in ('off_edge_abs_px', 'on_edge_abs_px')]
    n = len(off)
    off_mean_edge, on_mean_edge = off_edges.mean(-1), on_edges.mean(-1)
    iou_delta = on - off
    improved_material = int((iou_delta >= .01).sum())
    degraded_material = int((iou_delta <= -.01).sum())
    edge_mean = lambda edges: edges.mean(0).tolist() if n else [None] * 4
    crossings = {}
    for threshold in (.5, .75):
        before, after = off >= threshold, on >= threshold
        crossings[str(threshold)] = dict(
            off_at_or_above_count=int(before.sum()), on_at_or_above_count=int(after.sum()),
            upward_count=int((~before & after).sum()), downward_count=int((before & ~after).sum()))
    return dict(total_gt=total_gt, matched_gt=n,
                unmatched_gt=None if total_gt is None else total_gt - n,
                coarse_iou=_distribution(coarse), off_iou=_distribution(off),
                on_iou=_distribution(on), iou_delta=_distribution(iou_delta),
                off_edge_mae_px=edge_mean(off_edges), on_edge_mae_px=edge_mean(on_edges),
                edge_mae_delta_px=edge_mean(on_edges - off_edges),
                off_mean_edge_error_px=_distribution(off_mean_edge),
                on_mean_edge_error_px=_distribution(on_mean_edge),
                mean_edge_error_delta_px=_distribution(on_mean_edge - off_mean_edge),
                iou_change=_change_rates(iou_delta, IOU_EPS),
                mean_edge_change=_change_rates(on_mean_edge - off_mean_edge, EDGE_EPS_PX, False),
                iou_change_at_least_0_01=dict(
                    denominator=n, threshold=.01, improved_count=improved_material,
                    improved_percent=_percent(improved_material, n), degraded_count=degraded_material,
                    degraded_percent=_percent(degraded_material, n)),
                threshold_crossings=crossings)


def summarize_geometry(records):
    """Pool unique-image pair records; percentages use matched pairs as denominators."""
    values = {}
    for key in ('matched_gt_area', 'coarse_iou', 'off_iou', 'on_iou',
                'off_edge_abs_px', 'on_edge_abs_px'):
        combined = [value for record in records for value in record[key]]
        values[key] = torch.tensor(combined, dtype=torch.float64)
        if key.endswith('edge_abs_px'):
            values[key] = values[key].reshape(-1, 4)
    areas = values['matched_gt_area']
    masks = dict(overall=torch.ones(len(areas), dtype=torch.bool), **_size_masks(areas))
    totals = dict(overall=sum(record['total_gt'] for record in records))
    totals.update({name: sum(record['gt_size_counts'][name] for record in records)
                   for name in ('small', 'medium', 'large')})
    groups = {name: _summarize_pairs(values, mask, totals[name]) for name, mask in masks.items()}
    strata = {}
    for name, quality_mask in (('below_0_5', values['coarse_iou'] < .5),
                               ('at_least_0_5', values['coarse_iou'] >= .5)):
        # A quality stratum is defined only for existing matched pairs, not unmatched GT.
        strata[name] = {size: _summarize_pairs(values, mask & quality_mask, None)
                        for size, mask in masks.items()}
    return dict(unique_images=len(records), edge_order=list(EDGE_ORDER),
                area_definition='original annotation area: small <1024, medium [1024,9216), large >=9216',
                delta_definition='on minus off; larger IoU and smaller pixel error are better',
                denominator_definition='matched GT pairs, not all GT and not an independent coverage metric',
                groups=groups, coarse_iou_strata=strata)
