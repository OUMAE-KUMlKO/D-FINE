"""Offline geometry, classification and first-sampling diagnostics.

Input is CPU record shards from frozen inference plus COCO evaluator matches.
This module never constructs a model or changes its predictions.
"""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re

import numpy as np
from scipy.optimize import linear_sum_assignment


STAGES = ("coarse", "pre", "first_g5", "final")
THRESHOLDS = (0.3, 0.5, 0.75)
DIAGNOSTIC_THRESHOLDS = (0.5, 0.75)
DIAGNOSES = (
    "detected", "no_geometric_candidate", "true_class_not_in_top300",
    "matching_or_maxdet_competition",
)
REGIONS = ("target", "other", "background", "outside")
GROUPS = (
    "all", "small", "size_lt16", "size_16_to32", "size_ge32",
    "crowding_0", "crowding_1_2", "crowding_ge3",
)


def as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def box_iou(boxes, targets):
    """Pairwise IoU for normalized xyxy boxes, without clipping predictions."""
    boxes = as_numpy(boxes).astype(np.float64, copy=False).reshape(-1, 4)
    targets = as_numpy(targets).astype(np.float64, copy=False).reshape(-1, 4)
    intersection = np.maximum(
        np.minimum(boxes[:, None, 2:], targets[None, :, 2:])
        - np.maximum(boxes[:, None, :2], targets[None, :, :2]), 0,
    ).prod(axis=-1)
    area_a = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=-1)
    area_b = np.maximum(targets[:, 2:] - targets[:, :2], 0).prod(axis=-1)
    union = area_a[:, None] + area_b[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def coverage_matching(iou, threshold):
    """Maximize valid matched GT count first, then valid-edge total IoU.

    The bonus exceeds the largest possible change in total IoU. Invalid edges
    have zero reward and are discarded after the rectangular assignment.
    """
    iou = np.asarray(iou, dtype=np.float64)
    valid = iou >= threshold
    bonus = min(iou.shape) + 1
    query_ids, gt_ids = linear_sum_assignment(np.where(valid, bonus + iou, 0), maximize=True)
    selected = valid[query_ids, gt_ids]
    query_ids, gt_ids = query_ids[selected], gt_ids[selected]
    covered = np.zeros(iou.shape[1], dtype=bool)
    covered[gt_ids] = True
    return {
        "query_ids": query_ids, "gt_ids": gt_ids, "covered": covered,
        "any_overlap": valid.any(axis=0),
    }


def sampling_mass(points, weights, gt_boxes, target_id):
    """Head-mean attention mass in mutually exclusive regions.

    Stride 8 is the first three points. Conditional fractions divide the
    head-mean regional mass by the head-mean total mass in that point subset.
    Outside-image points take precedence over membership in a GT rectangle.
    """
    points, weights, gt_boxes = map(as_numpy, (points, weights, gt_boxes))
    inside_image = ((points >= 0) & (points <= 1)).all(axis=-1)
    in_boxes = (
        (points[..., None, :] >= gt_boxes[None, None, :, :2])
        & (points[..., None, :] <= gt_boxes[None, None, :, 2:])
    ).all(axis=-1)
    target = inside_image & in_boxes[..., target_id]
    any_gt = in_boxes.any(axis=-1)
    masks = {
        "target": target,
        "other": inside_image & any_gt & ~target,
        "background": inside_image & ~any_gt,
        "outside": ~inside_image,
    }
    result = {}
    for name, point_slice in (("all", slice(None)), ("stride8", slice(0, 3))):
        subset = weights[:, point_slice].astype(np.float64, copy=False)
        total = float(subset.sum(axis=-1).mean())
        result[name] = {"total_mass": total}
        for region, mask in masks.items():
            mass = float((subset * mask[:, point_slice]).sum(axis=-1).mean())
            result[name][region + "_mass"] = mass
            result[name][region + "_conditional"] = mass / total if total > 0 else None
    return result


def _groups(row):
    groups = ["all", row["size_bin"], row["crowding_bin"]]
    if row["area"] < 32 ** 2:
        groups.append("small")
    return groups


def _sampling_summary(rows):
    """Means per GT, associational only; unmatched GT remain in denominators."""
    counts = defaultdict(int)
    paired = defaultdict(int)
    sums = defaultdict(lambda: defaultdict(float))
    finite_counts = defaultdict(lambda: defaultdict(int))
    for row in rows:
        for threshold in DIAGNOSTIC_THRESHOLDS:
            threshold = str(threshold)
            for group in _groups(row):
                for outcome in ("all", row["diagnosis"][threshold]):
                    key = (threshold, group, outcome)
                    counts[key] += 1
                    if row["sampling"] is None:
                        continue
                    paired[key] += 1
                    for version, subsets in row["sampling"].items():
                        for subset, values in subsets.items():
                            for metric, value in values.items():
                                if value is not None:
                                    field = (version, subset, metric)
                                    sums[key][field] += value
                                    finite_counts[key][field] += 1
    result = {}
    for threshold in map(str, DIAGNOSTIC_THRESHOLDS):
        result[threshold] = {}
        for group in GROUPS:
            result[threshold][group] = {}
            for outcome in ("all",) + DIAGNOSES:
                key = (threshold, group, outcome)
                entry = {"n_gt": counts[key], "n_paired": paired[key], "means": {}}
                for (version, subset, metric), value in sums[key].items():
                    target = entry["means"].setdefault(version, {}).setdefault(subset, {})
                    target[metric] = value / finite_counts[key][(version, subset, metric)]
                result[threshold][group][outcome] = entry
    return result


def summarize_rows(rows, n_images, duplicates):
    summary = {
        "n_images": n_images, "n_gt": len(rows), "n_duplicate_images_skipped": duplicates,
        "definitions": {
            "coverage": "Class-agnostic maximum-cardinality one-to-one assignment, then maximum IoU; all GT compete before subgroup counting. Denominator is GT count, never pair count.",
            "one_to_one_gap": "Any-query-overlap GT count minus one-to-one-covered GT count.",
            "detected": "COCO evalImgs matched GT ids from the recorded detections, area=all and maxDets=100; categories merged after per-category evaluation.",
            "diagnosis_priority": list(DIAGNOSES),
            "postprocessor": "Multi-label top300 query/class entries: GT class need not be query argmax. Candidate tests use final boxes at the specified IoU.",
            "top1_auxiliary": "GT with an IoU-qualified query whose argmax is the GT class; auxiliary only, not a prerequisite for COCO detection.",
            "fixed_correspondence": "One maximum-total-IoU Hungarian assignment on coarse boxes, no threshold; unmatched GT retained with null query id.",
            "sampling": "Use the fixed coarse query and recorded first-sampling attention weights; sum point weights then average heads. Target/other/background/outside are disjoint; outside image has priority.",
            "stride8": "First three of twelve points; report mass relative to all points and conditional fractions within those three points.",
            "original_vs_actual": "Same recorded weights, alternate recorded coordinates. Geometric redistribution only, not a full OFF counterfactual or causal effect.",
            "size": "Original annotation area: small < 32^2; size bins <16^2, [16^2,32^2), >=32^2.",
            "crowding": "Count other GT rectangles with positive-area intersection; bins 0, 1-2, >=3.",
            "classification": "GT class rank = 1 + number of strictly larger logits; tied ranks may share 1. Raw scores from different heads are not compared.",
            "box_geometry": "Normalized xyxy boxes and points; IoU uses recorded boxes without clipping; image bounds include 0 and 1.",
            "sampling_summary": "Arithmetic mean of per-GT statistics among paired GT; n_gt includes unpaired, n_paired gives sampling denominator. Stratification is descriptive, not causal.",
        },
        "coverage": {}, "diagnostics": {}, "fixed_classification": {},
    }
    grouped = {group: [] for group in GROUPS}
    for row in rows:
        for group in _groups(row):
            grouped[group].append(row)
    for stage in STAGES:
        summary["coverage"][stage] = {}
        for threshold in map(str, THRESHOLDS):
            summary["coverage"][stage][threshold] = {}
            for group, subset in grouped.items():
                n = len(subset)
                covered = sum(r["coverage"][stage][threshold]["one_to_one"] for r in subset)
                overlap = sum(r["coverage"][stage][threshold]["any_query"] for r in subset)
                summary["coverage"][stage][threshold][group] = {
                    "n_gt": n, "one_to_one_covered": covered, "any_query_overlap": overlap,
                    "one_to_one_gap": overlap - covered,
                    "one_to_one_rate": covered / n if n else None,
                    "any_query_rate": overlap / n if n else None,
                    "gap_rate": (overlap - covered) / n if n else None,
                }
    for threshold in map(str, DIAGNOSTIC_THRESHOLDS):
        summary["diagnostics"][threshold] = {}
        for group, subset in grouped.items():
            n = len(subset)
            counts = {outcome: sum(r["diagnosis"][threshold] == outcome for r in subset) for outcome in DIAGNOSES}
            geometric = sum(r["coverage"]["final"][threshold]["any_query"] for r in subset)
            top1 = sum(r["top1_auxiliary"][threshold] for r in subset)
            summary["diagnostics"][threshold][group] = {
                "n_gt": n, "counts": counts,
                "rates": {key: value / n if n else None for key, value in counts.items()},
                "top1_auxiliary_gt_count": top1,
                "top1_auxiliary_rate_all_gt": top1 / n if n else None,
                "top1_auxiliary_rate_geometric_gt": top1 / geometric if geometric else None,
            }
    for group, subset in grouped.items():
        summary["fixed_classification"][group] = {}
        for stage in ("coarse", "pre", "final"):
            classified = [r["fixed_classification"][stage] for r in subset if r["fixed_query_id"] is not None]
            n = len(classified)
            summary["fixed_classification"][group][stage] = {
                "n_paired": n,
                "top1_rate": sum(c["top1_correct"] for c in classified) / n if n else None,
                "mean_gt_class_rank": sum(c["gt_class_rank"] for c in classified) / n if n else None,
            }
    summary["sampling"] = _sampling_summary(rows)
    return summary


def analyze_records(records, coco_matches):
    """Return (JSON-serializable summary, per-GT rows); first image wins."""
    seen, rows = set(), []
    duplicates = 0
    for record in records:
        image_id = int(record["image_id"])
        if image_id in seen:
            duplicates += 1
            continue
        seen.add(image_id)
        gt_boxes = as_numpy(record["gt_boxes"]).reshape(-1, 4)
        gt_labels = as_numpy(record["gt_labels"]).astype(int)
        gt_areas = as_numpy(record["gt_area"])
        gt_ids = as_numpy(record["gt_ids"])
        n_gt = len(gt_boxes)
        ious = {stage: box_iou(record["boxes"][stage], gt_boxes) for stage in STAGES}
        assignments = {
            stage: {str(t): coverage_matching(iou, t) for t in THRESHOLDS}
            for stage, iou in ious.items()
        }
        fixed_queries = np.full(n_gt, -1, dtype=int)
        query_ids, target_ids = linear_sum_assignment(ious["coarse"], maximize=True)
        fixed_queries[target_ids] = query_ids
        crowding = (box_iou(gt_boxes, gt_boxes) > 0).sum(axis=0) - 1
        logits = {stage: as_numpy(record["logits"][stage]) for stage in ("coarse", "pre", "final")}
        final_top1 = logits["final"].argmax(axis=-1)
        post_queries = as_numpy(record["post_query_ids"]).astype(int)
        post_labels = as_numpy(record["post_labels"]).astype(int)
        matched = {
            str(t): set(map(int, coco_matches[str(image_id)][str(t)]))
            for t in DIAGNOSTIC_THRESHOLDS
        }
        locations = as_numpy(record["locations"])
        original = as_numpy(record["original_locations"])
        weights = as_numpy(record["attention_weights"])
        for gt_index in range(n_gt):
            area, label = float(gt_areas[gt_index]), int(gt_labels[gt_index])
            query_id = int(fixed_queries[gt_index])
            neighbor_count = max(0, int(crowding[gt_index]))
            row = {
                "image_id": image_id, "gt_id": int(gt_ids[gt_index]), "gt_label": label,
                "area": area,
                "size_bin": "size_lt16" if area < 16 ** 2 else "size_16_to32" if area < 32 ** 2 else "size_ge32",
                "crowding_count": neighbor_count,
                "crowding_bin": "crowding_0" if neighbor_count == 0 else "crowding_1_2" if neighbor_count <= 2 else "crowding_ge3",
                "fixed_query_id": query_id if query_id >= 0 else None,
                "fixed_coarse_iou": float(ious["coarse"][query_id, gt_index]) if query_id >= 0 else None,
                "coverage": {}, "max_iou": {}, "diagnosis": {}, "top1_auxiliary": {},
                "fixed_classification": {}, "sampling": None,
            }
            for stage in STAGES:
                row["max_iou"][stage] = float(ious[stage][:, gt_index].max()) if len(ious[stage]) else 0.0
                row["coverage"][stage] = {
                    threshold: {"one_to_one": bool(result["covered"][gt_index]), "any_query": bool(result["any_overlap"][gt_index])}
                    for threshold, result in assignments[stage].items()
                }
            for threshold in DIAGNOSTIC_THRESHOLDS:
                key = str(threshold)
                geometric = ious["final"][:, gt_index] >= threshold
                true_class_post = (post_labels == label) & geometric[post_queries]
                row["top1_auxiliary"][key] = bool((geometric & (final_top1 == label)).any())
                if row["gt_id"] in matched[key]:
                    diagnosis = "detected"
                elif not geometric.any():
                    diagnosis = "no_geometric_candidate"
                elif not true_class_post.any():
                    diagnosis = "true_class_not_in_top300"
                else:
                    diagnosis = "matching_or_maxdet_competition"
                row["diagnosis"][key] = diagnosis
            if query_id >= 0:
                for stage, scores in logits.items():
                    score = scores[query_id]
                    row["fixed_classification"][stage] = {
                        "top1_correct": bool(score.argmax() == label),
                        "gt_class_rank": int((score > score[label]).sum()) + 1,
                    }
                actual_mass = sampling_mass(locations[query_id], weights[query_id], gt_boxes, gt_index)
                original_mass = sampling_mass(original[query_id], weights[query_id], gt_boxes, gt_index)
                delta = {
                    subset: {
                        metric: value - original_mass[subset][metric]
                        if value is not None and original_mass[subset][metric] is not None else None
                        for metric, value in values.items()
                    }
                    for subset, values in actual_mass.items()
                }
                row["sampling"] = {"actual": actual_mass, "original": original_mass, "delta_actual_minus_original": delta}
            rows.append(row)
    return summarize_rows(rows, len(seen), duplicates), rows


def iter_records(input_dir):
    """Load one rank shard at a time, in numeric rank order."""
    import torch

    shards = list(Path(input_dir).glob("records_rank*.pt"))
    shards.sort(key=lambda path: int(re.fullmatch(r"records_rank(\d+)\.pt", path.name).group(1)))
    if not shards:
        raise FileNotFoundError(f"No records_rank*.pt files in {input_dir}")
    for path in shards:
        yield from torch.load(path, map_location="cpu", weights_only=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Output directory; defaults to input directory")
    args = parser.parse_args(argv)
    output = args.output or args.input_dir
    with (args.input_dir / "coco_matches.json").open() as handle:
        coco_matches = json.load(handle)
    summary, rows = analyze_records(iter_records(args.input_dir), coco_matches)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
    with gzip.open(output / "gt_records.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(rows, handle, separators=(",", ":"), allow_nan=False)
    print(f"Wrote {summary['n_images']} images / {summary['n_gt']} GT to {output}")


if __name__ == "__main__":
    main()
