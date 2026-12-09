"""CPU-only information diagnostics for one frozen encoder candidate pool.

The local support rule never sees GT or class labels. GT ownership, similarity,
and the oracle are descriptive diagnostics; the logit probe is not final AP.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit

try:
    from .query_representation_metrics import box_iou
except ImportError:
    from query_representation_metrics import box_iou


ALPHA = 0.25
IOU_BINS = ("all", "lt_0_3", "0_3_to_0_5", "0_5_to_0_75", "ge_0_75")
PAIR_FIELDS = (
    "coarse_iou", "final_iou", "final_top1_correct", "support_count", "local_count",
    "same_gt_geometry_count", "same_gt_reliable_count", "other_gt_geometry_count",
    "local_same_gt_geometry_count", "local_same_gt_reliable_count", "local_other_gt_geometry_count",
    "all_unselected_same_gt_geometry_count", "all_unselected_same_gt_reliable_count",
    "all_unselected_other_gt_geometry_count", "top8_best_gt_iou", "local_best_gt_iou",
    "all_unselected_best_gt_iou", "local_has_reliable_same_gt", "all_unselected_has_reliable_same_gt",
    "top8_reliable_iou_gain_ge_0_05", "same_gt_cosine_mean", "other_gt_cosine_mean",
    "base_before_top1_correct", "base_before_gt_margin", "mixed_top1_correct", "mixed_gt_margin",
    "oracle_support_count", "oracle_top1_correct", "oracle_gt_margin",
)
GT_FIELDS = (
    "paired", "selected_best_iou", "unselected_best_iou", "final_best_iou",
    "selected_reliable_count", "unselected_reliable_count",
)


def _xyxy(boxes):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.concatenate((boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2), axis=1)


def _maximum(values):
    return float(np.max(values)) if np.size(values) else 0.0


def _mean(values):
    return float(np.mean(values)) if np.size(values) else None


def _classification(logits, label):
    other = np.delete(logits, label)
    return bool(np.argmax(logits) == label), float(logits[label] - np.max(other)) if len(other) else None


def _normalize_memory(memory):
    """Per-vector LayerNorm(eps=1e-5, no affine), then L2; zero vectors stay zero."""
    memory = np.asarray(memory, dtype=np.float64)
    centered = memory - memory.mean(axis=-1, keepdims=True)
    normalized = centered / np.sqrt(np.mean(centered ** 2, axis=-1, keepdims=True) + 1e-5)
    norms = np.linalg.norm(normalized, axis=-1, keepdims=True)
    return np.divide(normalized, norms, out=np.zeros_like(normalized), where=norms > 0)


def _quality(indices, scores, best_iou, geometry, reliable, has_gt):
    n = len(indices)
    iou_n = n if has_gt else 0
    return {
        "n": n,
        "c_score_sum": float(scores[indices].sum()),
        "c_score_mean": _mean(scores[indices]),
        "best_gt_iou_sum": float(best_iou[indices].sum()) if has_gt else 0.0,
        "best_gt_iou_n": iou_n,
        "best_gt_iou_mean": _mean(best_iou[indices]) if has_gt else None,
        "iou_ge_0_5_count": int(geometry[indices].sum()),
        "reliable_count": int(reliable[indices].sum()),
        "iou_ge_0_5_rate": float(geometry[indices].mean()) if n else None,
        "reliable_rate": float(reliable[indices].mean()) if n else None,
    }


def analyze_image(row):
    """Return JSON-native image, all-GT, fixed-pair, and candidate-quality rows.

    Input boxes are normalized cxcywh except gt_boxes (xyxy). pool_logits are
    C-rescored logits; base_logits are the original *linear* encoder head on
    memory. Empty actual/oracle support leaves the original query unchanged.
    """
    image_id = int(row["image_id"])
    boxes = np.asarray(row["pool_boxes"], dtype=np.float64).reshape(-1, 4)
    logits = np.asarray(row["pool_logits"], dtype=np.float64)
    base_logits = np.asarray(row["base_logits"], dtype=np.float64)
    selected = np.asarray(row["selected_indices"], dtype=np.int64)
    gt_boxes = np.asarray(row["gt_boxes"], dtype=np.float64).reshape(-1, 4)
    gt_labels = np.asarray(row["gt_labels"], dtype=np.int64)
    gt_area = np.asarray(row["gt_area"], dtype=np.float64)
    final_logits = np.asarray(row["final_logits"], dtype=np.float64)
    height, width = row["input_hw"]
    n, g = len(boxes), len(gt_boxes)
    selected_mask = np.zeros(n, dtype=bool)
    selected_mask[selected] = True
    unselected = np.flatnonzero(~selected_mask)
    iou = box_iou(_xyxy(boxes), gt_boxes)
    final_iou = box_iou(_xyxy(row["final_boxes"]), gt_boxes)
    top1 = logits.argmax(axis=-1)
    scores = expit(logits.max(axis=-1))
    owner = iou.argmax(axis=1) if g else np.full(n, -1)
    best_iou = iou.max(axis=1) if g else np.zeros(n)
    geometry = best_iou >= 0.5
    reliable = geometry & (top1 == gt_labels[owner]) if g else np.zeros(n, dtype=bool)
    query_ids, gt_ids = linear_sum_assignment(iou[selected], maximize=True)
    paired_gt = set(gt_ids.tolist())
    gt_rows = []
    for gt_id in range(g):
        same_reliable = reliable & (owner == gt_id)
        gt_rows.append({
            "image_id": image_id, "gt_index": gt_id, "gt_label": int(gt_labels[gt_id]),
            "area": float(gt_area[gt_id]), "small": bool(gt_area[gt_id] < 32 ** 2),
            "paired": gt_id in paired_gt,
            "selected_best_iou": _maximum(iou[selected, gt_id]),
            "unselected_best_iou": _maximum(iou[unselected, gt_id]),
            "final_best_iou": _maximum(final_iou[:, gt_id]),
            "selected_reliable_count": int(same_reliable[selected].sum()),
            "unselected_reliable_count": int(same_reliable[unselected].sum()),
        })
    normalized_memory = _normalize_memory(row["memory"])
    pair_rows = []
    for query_id, gt_id in zip(query_ids, gt_ids):
        query_id, gt_id = int(query_id), int(gt_id)
        pool_id = int(selected[query_id])
        sx, sy = max(boxes[pool_id, 2], 8 / width), max(boxes[pool_id, 3], 8 / height)
        delta = boxes[unselected, :2] - boxes[pool_id, :2]
        local_mask = (np.abs(delta[:, 0]) <= sx) & (np.abs(delta[:, 1]) <= sy)
        local = unselected[local_mask]
        distances = ((delta[local_mask] / [sx, sy]) ** 2).sum(axis=-1)
        support = local[np.argsort(distances, kind="stable")[:8]]
        same_geometry = geometry & (owner == gt_id)
        same_reliable = reliable & (owner == gt_id)
        other_geometry = geometry & (owner != gt_id)
        same_support = support[same_geometry[support]]
        other_support = support[other_geometry[support]]
        oracle_support = support[same_reliable[support]]
        before = base_logits[pool_id]
        mixed = (1 - ALPHA) * before + ALPHA * base_logits[support].mean(axis=0) if len(support) else before
        oracle = (1 - ALPHA) * before + ALPHA * base_logits[oracle_support].mean(axis=0) if len(oracle_support) else before
        label = int(gt_labels[gt_id])
        before_correct, before_margin = _classification(before, label)
        mixed_correct, mixed_margin = _classification(mixed, label)
        oracle_correct, oracle_margin = _classification(oracle, label)
        coarse_iou = float(iou[pool_id, gt_id])
        entry = {
            "image_id": image_id, "gt_index": gt_id, "gt_label": label,
            "small": bool(gt_area[gt_id] < 32 ** 2), "query_index": query_id, "pool_index": pool_id,
            "coarse_iou": coarse_iou, "final_iou": float(final_iou[query_id, gt_id]),
            "final_top1_correct": bool(final_logits[query_id].argmax() == label),
            "support_indices": support.tolist(), "support_count": len(support), "local_count": len(local),
            "same_gt_geometry_count": int(same_geometry[support].sum()),
            "same_gt_reliable_count": int(same_reliable[support].sum()),
            "other_gt_geometry_count": int(other_geometry[support].sum()),
            "top8_best_gt_iou": _maximum(iou[support, gt_id]),
            "local_best_gt_iou": _maximum(iou[local, gt_id]),
            "all_unselected_best_gt_iou": _maximum(iou[unselected, gt_id]),
            "local_has_reliable_same_gt": bool(same_reliable[local].any()),
            "all_unselected_has_reliable_same_gt": bool(same_reliable[unselected].any()),
            "top8_reliable_iou_gain_ge_0_05": bool((iou[oracle_support, gt_id] >= coarse_iou + 0.05).any()),
            "same_gt_cosine_mean": _mean(normalized_memory[same_support] @ normalized_memory[pool_id]),
            "other_gt_cosine_mean": _mean(normalized_memory[other_support] @ normalized_memory[pool_id]),
            "base_before_top1_correct": before_correct, "base_before_gt_margin": before_margin,
            "mixed_top1_correct": mixed_correct, "mixed_gt_margin": mixed_margin,
            "oracle_support_count": len(oracle_support), "oracle_diagnostic_only": True,
            "oracle_top1_correct": oracle_correct, "oracle_gt_margin": oracle_margin,
        }
        for prefix, indices in (("local", local), ("all_unselected", unselected)):
            entry.update({
                prefix + "_same_gt_geometry_count": int(same_geometry[indices].sum()),
                prefix + "_same_gt_reliable_count": int(same_reliable[indices].sum()),
                prefix + "_other_gt_geometry_count": int(other_geometry[indices].sum()),
            })
        pair_rows.append(entry)
    return {
        "image_id": image_id, "gt_rows": gt_rows, "pair_rows": pair_rows,
        "candidate_quality": {
            "selected": _quality(selected, scores, best_iou, geometry, reliable, bool(g)),
            "unselected": _quality(unselected, scores, best_iou, geometry, reliable, bool(g)),
        },
    }


def _iou_bin(value):
    if value < 0.3:
        return "lt_0_3"
    if value < 0.5:
        return "0_3_to_0_5"
    if value < 0.75:
        return "0_5_to_0_75"
    return "ge_0_75"


def _probe_summary(rows, prefix):
    n = len(rows)
    before = sum(row["base_before_top1_correct"] for row in rows)
    after = sum(row[prefix + "_top1_correct"] for row in rows)
    before_margins = [row["base_before_gt_margin"] for row in rows if row["base_before_gt_margin"] is not None]
    after_margins = [row[prefix + "_gt_margin"] for row in rows if row[prefix + "_gt_margin"] is not None]
    deltas = [row[prefix + "_gt_margin"] - row["base_before_gt_margin"] for row in rows if row["base_before_gt_margin"] is not None and row[prefix + "_gt_margin"] is not None]
    return {
        "n": n, "before_top1_count": before, "after_top1_count": after,
        "before_top1_rate": before / n if n else None, "after_top1_rate": after / n if n else None,
        "before_gt_margin_mean": _mean(before_margins), "before_gt_margin_n": len(before_margins),
        "after_gt_margin_mean": _mean(after_margins), "after_gt_margin_n": len(after_margins),
        "gt_margin_delta_mean": _mean(deltas), "gt_margin_delta_n": len(deltas),
        "top1_improved_count": sum(not row["base_before_top1_correct"] and row[prefix + "_top1_correct"] for row in rows),
        "top1_worsened_count": sum(row["base_before_top1_correct"] and not row[prefix + "_top1_correct"] for row in rows),
    }


def _aggregate(rows, fields, probes):
    means, counts, denominators = {}, {}, {}
    for field in fields:
        values = [row[field] for row in rows if row[field] is not None]
        denominators[field] = len(values)
        means[field] = _mean(values)
        if field.endswith("_count") or field.endswith("_correct") or field.startswith(("local_has_", "all_unselected_has_", "top8_reliable_")) or field == "paired":
            counts[field] = int(sum(values))
    result = {"n": len(rows), "means": means, "counts": counts, "denominators": denominators}
    if probes:
        result["probes"] = {
            "actual_all_pairs": _probe_summary(rows, "mixed"),
            "actual_with_support": _probe_summary([row for row in rows if row["support_count"]], "mixed"),
            "oracle_all_pairs": _probe_summary(rows, "oracle"),
            "oracle_with_support": _probe_summary([row for row in rows if row["oracle_support_count"]], "oracle"),
        }
    return result


def _group_rows(rows, fields, iou_field, probes=False):
    groups = {size: {name: [] for name in IOU_BINS} for size in ("all", "small")}
    for row in rows:
        for size in (("all", "small") if row["small"] else ("all",)):
            groups[size]["all"].append(row)
            groups[size][_iou_bin(row[iou_field])].append(row)
    return {size: {name: _aggregate(subset, fields, probes) for name, subset in bins.items()} for size, bins in groups.items()}


def summarize_images(records):
    """Aggregate analyze_image outputs; every field reports its valid denominator."""
    records = list(records)
    gt_rows = [row for record in records for row in record["gt_rows"]]
    pair_rows = [row for record in records for row in record["pair_rows"]]
    quality = {}
    for name in ("selected", "unselected"):
        entries = [record["candidate_quality"][name] for record in records]
        sums = {key: sum(entry[key] for entry in entries) for key in (
            "n", "c_score_sum", "best_gt_iou_sum", "best_gt_iou_n", "iou_ge_0_5_count", "reliable_count",
        )}
        n, iou_n = sums["n"], sums["best_gt_iou_n"]
        sums.update({
            "c_score_mean": sums["c_score_sum"] / n if n else None,
            "best_gt_iou_mean": sums["best_gt_iou_sum"] / iou_n if iou_n else None,
            "iou_ge_0_5_rate": sums["iou_ge_0_5_count"] / n if n else None,
            "reliable_rate": sums["reliable_count"] / n if n else None,
        })
        quality[name] = sums
    return {
        "n_images": len(records), "n_gt": len(gt_rows), "n_pairs": len(pair_rows),
        "candidate_quality": quality,
        "gt_groups": _group_rows(gt_rows, GT_FIELDS, "selected_best_iou"),
        "pair_groups": _group_rows(pair_rows, PAIR_FIELDS, "coarse_iou", probes=True),
        "definitions": {
            "support_rule": "Exclude every selected index; abs(dx)<=max(query_w,8/W), abs(dy)<=max(query_h,8/H); stable ascending (dx/sx)^2+(dy/sy)^2, at most 8. No GT, class, or score selection.",
            "empty_support": "Keep original query logits for actual and oracle probes; report with-support subsets separately. Empty candidate-set best IoU is 0.",
            "candidate_quality": "C score is sigmoid(max pool_logits). IoU>=0.5 and reliable rates divide by candidate count including empty-GT images; best-GT-IoU means exclude empty-GT images, with best_gt_iou_n explicit.",
            "ownership": "Each candidate belongs only to its maximum-IoU GT (first index breaks ties). Geometric means max IoU>=0.5; reliable additionally requires C argmax==owner GT class.",
            "fixed_pairs": "Maximum-total-IoU Hungarian assignment on selected coarse boxes, no threshold. Pair statistics are not coverage; gt_groups retain every GT including unmatched GT.",
            "groups": "all/small (original area<32^2), each with [0,.3), [.3,.5), [.5,.75), [.75,1] and all. Pairs use their assigned coarse IoU; GT rows use independent selected_best_iou.",
            "aggregation": "means exclude null and denominators give the non-null count; boolean means are rates and counts are true totals. *_count fields have sum counts and arithmetic means. Similarity averages are per-pair, not per-support.",
            "cosine": "LayerNorm(eps=1e-5, no affine) then L2 on original pool_memory; zero vectors stay zero. Means compare query to same/other-GT geometric top8 supports; null for empty groups. Information difference only, not proof of complementarity.",
            "probe": "Zero-training content readability only: (1-alpha)*original query + alpha*mean(top8 original memory), alpha=0.25. Original linear encoder-head logits mix exactly, including bias. GT margin=GT logit-max other logit. Not decoder output or final AP.",
            "oracle": "diagnostic_only: mix only reliable same-GT candidates already in the actual top8; no GT-assisted inference or reselection. Separate oracle_with_support denominator.",
        },
        "probe_alpha": ALPHA, "oracle_diagnostic_only": True,
    }
