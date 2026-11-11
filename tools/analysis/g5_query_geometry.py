"""Offline, CPU-only geometry diagnostics for cached G5 encoder candidates.

Boxes are normalized ``cx, cy, w, h``; this module imports only NumPy/SciPy
and the standard library, so it does not initialize the detector or CUDA.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


POOL_SIZES = (300, 600, 900, 1200, 1800, 2400, "full")
THRESHOLDS = (0.1, 0.3, 0.5)
SIZE_GROUPS = ("all", "<=8", "8-16", "16-32", ">32")


def _boxes(value):
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0:
        return array.reshape(0, 4)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError("boxes must have shape [N, 4]")
    return array


def select_pool(logits, valid, spatial_shapes, m, policy="global"):
    """Select valid candidates by max class logit, returning descending scores.

    Balanced selection retains the global Top300 and allocates the *additional*
    slots to the three levels in proportions 0.75/0.20/0.05. Unavailable level
    slots are filled globally. Equal scores use input order; non-tied global
    selection agrees with ``torch.topk(logits.max(-1), m)`` on valid candidates.
    """
    logits = np.asarray(logits)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    if logits.ndim != 2 or logits.shape[1] == 0 or logits.shape[0] != len(valid):
        raise ValueError("logits must be [N, C] and valid must contain N entries")
    if policy not in ("global", "balanced"):
        raise ValueError(f"unknown pool policy: {policy}")
    if int(m) != m or m < 0:
        raise ValueError("m must be a non-negative integer")
    scores = np.max(logits, axis=1)
    ranked = np.flatnonzero(valid & np.isfinite(scores))
    ranked = ranked[np.argsort(-scores[ranked], kind="stable")]
    count = min(int(m), len(ranked))
    if policy == "global" or count <= 300:
        return ranked[:count]

    shapes = np.asarray(spatial_shapes, dtype=np.int64)
    if shapes.shape != (3, 2) or np.any(shapes < 0) or np.prod(shapes, axis=1).sum() != len(valid):
        raise ValueError("balanced selection needs three spatial shapes summing to N")
    ends = np.cumsum(np.prod(shapes, axis=1))
    levels = np.searchsorted(ends, ranked, side="right")
    picked = np.zeros(len(valid), dtype=bool)
    picked[ranked[:300]] = True
    raw_quota = (count - 300) * np.array([0.75, 0.20, 0.05])
    quota = np.floor(raw_quota).astype(int)
    remainder = count - 300 - int(quota.sum())
    quota[np.argsort(-(raw_quota - quota), kind="stable")[:remainder]] += 1
    for level, slots in enumerate(quota):
        candidates = ranked[(levels == level) & ~picked[ranked]]
        picked[candidates[:slots]] = True
    missing = count - int(picked.sum())
    if missing:
        picked[ranked[~picked[ranked]][:missing]] = True
    return ranked[picked[ranked]]


def pairwise_iou(boxes_cxcywh, gt_cxcywh):
    """Return [N, G] IoU; degenerate or non-finite boxes have zero IoU."""
    boxes, gt = _boxes(boxes_cxcywh), _boxes(gt_cxcywh)
    widths, gt_widths = np.maximum(boxes[:, 2:], 0), np.maximum(gt[:, 2:], 0)
    lo = np.maximum(boxes[:, None, :2] - widths[:, None] / 2,
                    gt[None, :, :2] - gt_widths[None] / 2)
    hi = np.minimum(boxes[:, None, :2] + widths[:, None] / 2,
                    gt[None, :, :2] + gt_widths[None] / 2)
    intersection = np.prod(np.maximum(hi - lo, 0), axis=-1)
    union = np.prod(widths, axis=1)[:, None] + np.prod(gt_widths, axis=1)[None] - intersection
    result = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    result[~np.isfinite(result)] = 0
    return result


def associate(boxes, gt_boxes, rule="hybrid", margin=0.05):
    """Construct existence edges and one-owner relation labels.

    ``owner == -1`` is background and ``owner == -2`` is ambiguous. Existence
    edges remain multi-positive for ambiguous candidates; relation supervision
    should use only ``owner >= 0``. Representatives may use all eligible edges.
    """
    boxes, gt = _boxes(boxes), _boxes(gt_boxes)
    if rule not in ("strict", "relaxed", "hybrid"):
        raise ValueError(f"unknown association rule: {rule}")
    if margin < 0:
        raise ValueError("ambiguity margin must be non-negative")
    iou = pairwise_iou(boxes, gt)
    delta = np.abs(boxes[:, None, :2] - gt[None, :, :2])
    candidate_area = np.prod(np.maximum(boxes[:, 2:], 0), axis=1)[:, None]
    gt_area = np.prod(np.maximum(gt[:, 2:], 0), axis=1)[None]
    ratio = np.divide(candidate_area, gt_area, out=np.zeros_like(iou), where=gt_area > 0)
    scale_ok = (ratio >= 0.25) & (ratio <= 4.0)
    strict = iou >= 0.3
    if rule == "strict":
        eligible = strict
    elif rule == "relaxed":
        eligible = (iou >= 0.1) & np.all(delta <= gt[None, :, 2:] * 0.75, axis=-1) & scale_ok
    else:
        eligible = strict | ((iou >= 0.05) & np.all(delta <= gt[None, :, 2:] * 0.5, axis=-1) & scale_ok)
    owner = np.full(len(boxes), -1, dtype=np.int64)
    if len(gt):
        eligible_iou = np.where(eligible, iou, -np.inf)
        has_positive = eligible.any(axis=1)
        owner[has_positive] = eligible_iou[has_positive].argmax(axis=1)
        if len(gt) > 1:
            multiple = np.flatnonzero(eligible.sum(axis=1) > 1)
            best_two = np.partition(eligible_iou[multiple], -2, axis=1)[:, -2:]
            ambiguous = multiple[(best_two[:, 1] - best_two[:, 0]) < margin]
            owner[ambiguous] = -2
    return {"owner": owner, "eligible": eligible, "iou": iou}


def representatives(boxes, logits, gt_boxes, gt_labels, association, mode="geometry"):
    """Choose unique representatives on eligible edges with Hungarian + dummies.

    Geometry cost is ``1-IoU + mean(abs(box-gt)/[gt_w,gt_h,gt_w,gt_h])``.
    Joint cost adds ``-log(sigmoid(logit_of_gt_class))`` with unit weight.
    The dummy penalty prioritizes maximum eligible match cardinality before
    minimizing cost, and never forces an ineligible candidate onto a GT.
    """
    boxes, gt = _boxes(boxes), _boxes(gt_boxes)
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(gt_labels, dtype=np.int64).reshape(-1)
    eligible = np.asarray(association["eligible"], dtype=bool)
    iou = np.asarray(association["iou"], dtype=np.float64)
    if mode not in ("geometry", "joint"):
        raise ValueError(f"unknown representative mode: {mode}")
    if eligible.shape != (len(boxes), len(gt)) or iou.shape != eligible.shape:
        raise ValueError("association arrays must have shape [N, G]")
    if logits.ndim != 2 or len(logits) != len(boxes) or len(labels) != len(gt):
        raise ValueError("logits/gt_labels do not match candidate/GT counts")
    empty = {"candidate_indices": np.empty(0, dtype=np.int64), "gt_indices": np.empty(0, dtype=np.int64)}
    if not eligible.any():
        return empty
    scale = np.maximum(np.tile(gt[:, 2:], (1, 2)), 1e-8)
    l1 = np.mean(np.abs(boxes[:, None] - gt[None]) / scale[None], axis=-1)
    cost = 1 - iou + l1
    if mode == "joint":
        if np.any(labels < 0) or np.any(labels >= logits.shape[1]):
            raise ValueError("GT class index is outside logits")
        cost += np.logaddexp(0, -logits[:, labels])
    eligible = eligible & np.isfinite(cost)
    if not eligible.any():
        return empty
    dummy_cost = (float(np.max(cost[eligible])) + 1) * (len(gt) + 1)
    assignment_cost = np.full((len(gt), len(boxes) + len(gt)), dummy_cost)
    assignment_cost[:, :len(boxes)] = np.where(eligible, cost, np.inf).T
    gt_indices, candidate_indices = linear_sum_assignment(assignment_cost)
    matched = candidate_indices < len(boxes)
    return {"candidate_indices": candidate_indices[matched], "gt_indices": gt_indices[matched]}


def _maximum_matches(edges):
    if not edges.size or not edges.any():
        return 0
    matching = maximum_bipartite_matching(csr_matrix(edges.T), perm_type="column")
    return int(np.count_nonzero(matching >= 0))


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _distribution(values):
    if not values:
        return {name: None for name in ("mean", "median", "p10", "p90", "min", "max")}
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "p10": float(np.percentile(values, 10)), "p90": float(np.percentile(values, 90)),
            "min": int(np.min(values)), "max": int(np.max(values))}


def _assignment_by_gt(result, gt_count):
    assignment = np.full(gt_count, -1, dtype=np.int64)
    assignment[result["gt_indices"]] = result["candidate_indices"]
    return assignment


def _association_accumulator(policy, rule):
    return {"policy": policy, "rule": rule, "requested_m": 1200,
            "candidate_count": 0, "gt_count": 0, "positive_candidate_count": 0,
            "positive_edge_count": 0, "background_candidate_count": 0,
            "ambiguous_candidate_count": 0, "multi_gt_candidate_count": 0,
            "different_class_conflict_count": 0, "uncovered_gt_count": 0,
            "per_gt_candidate_counts": [], "geometry_joint_shared_gt_count": 0,
            "geometry_joint_difference_count": 0,
            "by_size": {group: {"gt_count": 0, "uncovered_gt_count": 0, "positive_edge_count": 0}
                        for group in SIZE_GROUPS},
            "representatives": {mode: {"matched_gt_count": 0, "iou_sum": 0.0,
                                       "baseline_matched_trials": 0, "switch_count": 0,
                                       "lost_match_count": 0, "new_match_count": 0,
                                       "shared_matched_trials": 0, "identity_switch_count": 0}
                                for mode in ("geometry", "joint")}}


def analyze_cache(cache_dir, outfile):
    """Analyze per-image NPZ caches and write a deterministic JSON report.

    Required keys: boxes, logits, valid, spatial_shapes, gt_boxes, gt_labels,
    selected_indices. Optional input_size is [height, width], default [640,640].
    Size groups use sqrt(GT pixel area). Their matching capacities are computed
    independently; they need not add to the all-GT capacity. Rates with no
    denominator are JSON null. Only the immediate cache directory is read.
    """
    files = sorted(Path(cache_dir).glob("*.npz"))
    if not files:
        raise ValueError(f"no NPZ caches found in {cache_dir}")
    coverage = {}
    associations = {(policy, rule): _association_accumulator(policy, rule)
                    for policy in ("global", "balanced")
                    for rule in ("strict", "relaxed", "hybrid")}
    rng = np.random.default_rng(20261106)
    original_selection_mismatches = 0
    original_selection_set_mismatches = 0
    original_selection_set_difference_count = 0
    original_selection_order_only_mismatches = 0
    original_selected_invalid_count = 0
    total_gt = 0
    for cache_file in files:
        with np.load(cache_file, allow_pickle=False) as cache:
            boxes, gt = _boxes(cache["boxes"]), _boxes(cache["gt_boxes"])
            logits = np.asarray(cache["logits"])
            valid = np.asarray(cache["valid"], dtype=bool).reshape(-1)
            shapes = np.asarray(cache["spatial_shapes"])
            labels = np.asarray(cache["gt_labels"], dtype=np.int64).reshape(-1)
            original = np.asarray(cache["selected_indices"], dtype=np.int64).reshape(-1)
            input_size = np.asarray(cache.get("input_size", [640, 640]), dtype=float).reshape(2)
        if len(boxes) != len(valid) or len(gt) != len(labels):
            raise ValueError(f"inconsistent candidate/GT arrays in {cache_file}")
        if np.any(original < 0) or np.any(original >= len(boxes)):
            raise ValueError(f"out-of-range selected_indices in {cache_file}")
        full_indices = select_pool(logits, valid, shapes, len(boxes))
        rebuilt_original = full_indices[:len(original)]
        selection_mismatch = not np.array_equal(original, rebuilt_original)
        set_difference = set(original.tolist()).symmetric_difference(rebuilt_original.tolist())
        original_selection_mismatches += int(selection_mismatch)
        original_selection_set_mismatches += int(bool(set_difference))
        original_selection_set_difference_count += len(set_difference)
        original_selection_order_only_mismatches += int(selection_mismatch and not set_difference)
        original_valid = valid[original] & np.isfinite(np.max(logits[original], axis=1))
        original_selected_invalid_count += int((~original_valid).sum())
        original = original[original_valid]
        iou = pairwise_iou(boxes, gt)
        pixel_scale = np.array([input_size[1], input_size[0], input_size[1], input_size[0]])
        # Match the float32 cache/probe size convention at exact 8/16/32px edges.
        gt_sizes = np.sqrt(np.prod(np.maximum(gt[:, 2:], 0).astype(np.float32), axis=1)) * np.sqrt(input_size.prod())
        groups = {"all": np.ones(len(gt), dtype=bool), "<=8": gt_sizes <= 8,
                  "8-16": (gt_sizes > 8) & (gt_sizes <= 16),
                  "16-32": (gt_sizes > 16) & (gt_sizes <= 32), ">32": gt_sizes > 32}
        total_gt += len(gt)
        pools = {(policy, m): select_pool(logits, valid, shapes, len(boxes) if m == "full" else m, policy)
                 for policy in ("global", "balanced") for m in POOL_SIZES}
        for threshold in THRESHOLDS:
            edges = iou >= threshold
            baseline_covered = edges[original].any(axis=0)
            full_covered = edges[full_indices].any(axis=0)
            full_new = full_covered & ~baseline_covered
            for (policy, m), indices in pools.items():
                pool_edges = edges[indices]
                covered = pool_edges.any(axis=0)
                for group, mask in groups.items():
                    key = (policy, m, threshold, group)
                    if key not in coverage:
                        coverage[key] = {"policy": policy, "requested_m": m, "threshold": threshold,
                                         "group": group, "gt_count": 0, "covered_gt": 0,
                                         "maximum_matches": 0, "fixed_300_maximum_matches": 0,
                                         "newly_covered_gt": 0,
                                         "full_newly_covered_gt": 0, "baseline_covered_gt": 0,
                                         "full_covered_gt": 0, "selected_candidate_count": 0}
                    row = coverage[key]
                    row["gt_count"] += int(mask.sum())
                    row["covered_gt"] += int((covered & mask).sum())
                    matching_capacity = _maximum_matches(pool_edges[:, mask])
                    row["maximum_matches"] += matching_capacity
                    row["fixed_300_maximum_matches"] += min(300, matching_capacity)
                    row["newly_covered_gt"] += int((covered & full_new & mask).sum())
                    row["full_newly_covered_gt"] += int((full_new & mask).sum())
                    row["baseline_covered_gt"] += int((baseline_covered & mask).sum())
                    row["full_covered_gt"] += int((full_covered & mask).sum())
                    row["selected_candidate_count"] += len(indices)

        # The same three perturbations are reused across policies/rules/modes.
        perturbations = rng.normal(0, 0.5, size=(3, len(boxes), 4)) / pixel_scale
        perturbed_boxes = boxes[None] + perturbations
        perturbed_boxes[:, :, 2:] = np.maximum(perturbed_boxes[:, :, 2:], 1e-8)
        for policy in ("global", "balanced"):
            indices = pools[(policy, 1200)]
            pool_boxes, pool_logits = boxes[indices], logits[indices]
            for rule in ("strict", "relaxed", "hybrid"):
                row = associations[(policy, rule)]
                association = associate(pool_boxes, gt, rule=rule)
                eligible, owner = association["eligible"], association["owner"]
                per_candidate = eligible.sum(axis=1)
                per_gt = eligible.sum(axis=0)
                row["candidate_count"] += len(indices)
                row["gt_count"] += len(gt)
                row["positive_candidate_count"] += int((per_candidate > 0).sum())
                row["positive_edge_count"] += int(per_gt.sum())
                row["background_candidate_count"] += int((owner == -1).sum())
                row["ambiguous_candidate_count"] += int((owner == -2).sum())
                row["multi_gt_candidate_count"] += int((per_candidate > 1).sum())
                row["uncovered_gt_count"] += int((per_gt == 0).sum())
                row["per_gt_candidate_counts"].extend(per_gt.tolist())
                for group, mask in groups.items():
                    row["by_size"][group]["gt_count"] += int(mask.sum())
                    row["by_size"][group]["uncovered_gt_count"] += int(((per_gt == 0) & mask).sum())
                    row["by_size"][group]["positive_edge_count"] += int(per_gt[mask].sum())
                row["different_class_conflict_count"] += sum(
                    len(np.unique(labels[eligible[candidate]])) > 1
                    for candidate in np.flatnonzero(per_candidate > 1)
                )
                base = {}
                for mode in ("geometry", "joint"):
                    representative = representatives(pool_boxes, pool_logits, gt, labels, association, mode)
                    base[mode] = _assignment_by_gt(representative, len(gt))
                    stats = row["representatives"][mode]
                    stats["matched_gt_count"] += len(representative["gt_indices"])
                    stats["iou_sum"] += float(association["iou"][representative["candidate_indices"],
                                                                    representative["gt_indices"]].sum())
                shared = (base["geometry"] >= 0) & (base["joint"] >= 0)
                row["geometry_joint_shared_gt_count"] += int(shared.sum())
                row["geometry_joint_difference_count"] += int((shared & (base["geometry"] != base["joint"])).sum())
                for perturbed in perturbed_boxes[:, indices]:
                    perturbed_association = associate(perturbed, gt, rule=rule)
                    for mode in ("geometry", "joint"):
                        perturbed_result = representatives(perturbed, pool_logits, gt, labels, perturbed_association, mode)
                        current = _assignment_by_gt(perturbed_result, len(gt))
                        initial = base[mode]
                        was_matched, is_matched = initial >= 0, current >= 0
                        both = was_matched & is_matched
                        stats = row["representatives"][mode]
                        stats["baseline_matched_trials"] += int(was_matched.sum())
                        stats["switch_count"] += int((was_matched & (initial != current)).sum())
                        stats["lost_match_count"] += int((was_matched & ~is_matched).sum())
                        stats["new_match_count"] += int((~was_matched & is_matched).sum())
                        stats["shared_matched_trials"] += int(both.sum())
                        stats["identity_switch_count"] += int((both & (initial != current)).sum())

    for row in coverage.values():
        row["coverage"] = _ratio(row["covered_gt"], row["gt_count"])
        row["match_capacity"] = _ratio(row["maximum_matches"], row["gt_count"])
        row["fixed_300_match_capacity"] = _ratio(row["fixed_300_maximum_matches"], row["gt_count"])
        row["new_coverage_retention"] = _ratio(row["newly_covered_gt"], row["full_newly_covered_gt"])
        row["mean_selected"] = row.pop("selected_candidate_count") / len(files)
    for row in associations.values():
        row["candidates_per_gt"] = _distribution(row.pop("per_gt_candidate_counts"))
        row["positive_candidate_fraction"] = _ratio(row["positive_candidate_count"], row["candidate_count"])
        row["ambiguous_candidate_fraction"] = _ratio(row["ambiguous_candidate_count"], row["candidate_count"])
        row["uncovered_gt_fraction"] = _ratio(row["uncovered_gt_count"], row["gt_count"])
        row["geometry_joint_difference_rate"] = _ratio(row["geometry_joint_difference_count"], row["geometry_joint_shared_gt_count"])
        for stats in row["representatives"].values():
            stats["unmatched_gt_count"] = row["gt_count"] - stats["matched_gt_count"]
            stats["mean_iou"] = _ratio(stats.pop("iou_sum"), stats["matched_gt_count"])
            stats["switch_rate"] = _ratio(stats["switch_count"], stats["baseline_matched_trials"])
            stats["identity_switch_rate"] = _ratio(stats["identity_switch_count"], stats["shared_matched_trials"])
    result = {"image_count": len(files), "gt_count": total_gt,
              "cache_dir": str(Path(cache_dir)), "original_selection_mismatch_images": original_selection_mismatches,
              "original_selection_set_mismatch_images": original_selection_set_mismatches,
              "original_selection_set_difference_count": original_selection_set_difference_count,
              "original_selection_order_only_mismatch_images": original_selection_order_only_mismatches,
              "original_selected_invalid_count": original_selected_invalid_count,
              "settings": {"pool_sizes": list(POOL_SIZES), "thresholds": list(THRESHOLDS),
                           "balanced_additional_quota": [0.75, 0.20, 0.05],
                           "size_metric": "sqrt(normalized GT area * input pixel area)",
                           "group_matching": "both unrestricted and fixed-300 theoretical capacities computed independently within each size group; groups cannot be added",
                           "fixed_300_maximum_matches": "sum across images of min(300, image matching capacity); oracle upper bound for fixed 300 selected queries",
                           "original_selected_invalid_count": "cached selected entries excluded by valid mask or non-finite max class logit",
                           "original_selection_set_difference_count": "sum of symmetric set difference sizes between cached and rebuilt selections, before invalid entries are removed",
                           "new_coverage_retention": "newly covered GT beyond cached Top300 / full valid pool new GT",
                           "ambiguity_margin": 0.05, "perturbation_seed": 20261106,
                           "perturbation_trials": 3, "perturbation_std_pixels": 0.5,
                           "perturbation_distribution": "independent Gaussian per cx/cy/w/h coordinate; positive sizes clipped at 1e-8",
                           "switch_rate": "changed or lost representative / baseline matched GT over all trials",
                           "identity_switch_rate": "changed representative / GT matched before and after perturbation",
                           "geometry_cost": "1-IoU + mean(abs(cxcywh-gt) / [gt_w,gt_h,gt_w,gt_h])",
                           "joint_class_cost": "negative log sigmoid of GT class, unit weight"},
              "coverage": list(coverage.values()), "associations": list(associations.values())}
    output = Path(outfile)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = analyze_cache(args.cache_dir, args.output)
    print(f"Analyzed {result['image_count']} images / {result['gt_count']} GT; wrote {args.output}")


if __name__ == "__main__":
    main()
