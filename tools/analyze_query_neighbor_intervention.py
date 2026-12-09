"""Analyze fixed query/GT pairs from the offline GT-assisted intervention."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch


ARMS = ("baseline", "neighbor", "background")
COMPARISONS = {
    "neighbor_minus_baseline": ("neighbor", "baseline"),
    "background_minus_baseline": ("background", "baseline"),
    "neighbor_minus_background": ("neighbor", "background"),
}
EFFECT_METRICS = ("pre_iou", "first_g5_iou", "final_iou") + tuple(
    f"{stage}_{metric}"
    for stage in ("pre", "final")
    for metric in ("gt_score", "margin", "top1_correct")
)


def _array(value, dtype=None):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def image_cluster_bootstrap(image_ids, differences, repetitions=1000, seed=0):
    """Resample whole images; divide sampled GT sums by sampled GT counts."""
    differences = np.asarray(differences, dtype=np.float64)
    _, inverse = np.unique(np.asarray(image_ids), return_inverse=True)
    n_images = len(np.unique(inverse))
    result = {
        "mean": float(differences.mean()) if len(differences) else None,
        "n_pairs": len(differences),
        "n_images": n_images,
        "repetitions": repetitions,
        "seed": seed,
        "ci95": None,
        "bootstrap_std": None,
    }
    if not len(differences):
        return result
    if repetitions < 2:
        raise ValueError("Bootstrap requires at least two repetitions")
    totals = np.bincount(inverse, weights=differences, minlength=n_images)
    counts = np.bincount(inverse, minlength=n_images)
    draws = np.random.default_rng(seed).integers(0, n_images, size=(repetitions, n_images))
    means = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    result["ci95"] = np.quantile(means, [0.025, 0.975]).tolist()
    result["bootstrap_std"] = float(np.std(means, ddof=1))
    return result


def _paired_iou(boxes, targets):
    intersection_wh = np.maximum(np.minimum(boxes[:, 2:], targets[:, 2:])
                                 - np.maximum(boxes[:, :2], targets[:, :2]), 0)
    intersection = intersection_wh.prod(axis=-1)
    areas = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=-1)
    target_areas = np.maximum(targets[:, 2:] - targets[:, :2], 0).prod(axis=-1)
    union = areas + target_areas - intersection
    return np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)


def _metrics(record, gt_indices, query_ids):
    targets = _array(record["gt_boxes"], np.float64)[gt_indices]
    labels = _array(record["gt_labels"], np.int64)[gt_indices]
    rows = np.arange(len(query_ids))
    metrics = {}
    for arm in ARMS:
        state = record["states"][arm]
        arm_metrics = {}
        for stage in ("pre", "first_g5", "final"):
            boxes = _array(state["boxes"][stage], np.float64)[query_ids]
            arm_metrics[f"{stage}_iou"] = _paired_iou(boxes, targets)
        for stage in ("pre", "final"):
            logits = _array(state["logits"][stage], np.float64)[query_ids]
            gt_logits = logits[rows, labels]
            arm_metrics[f"{stage}_gt_score"] = np.exp(-np.logaddexp(0, -gt_logits))
            arm_metrics[f"{stage}_top1_correct"] = (logits.argmax(axis=-1) == labels).astype(float)
            other_logits = logits.copy()
            other_logits[rows, labels] = -np.inf
            arm_metrics[f"{stage}_margin"] = gt_logits - other_logits.max(axis=-1)
        arm_metrics["first_query_relative_l2"] = _array(
            state["first_query_relative_l2"], np.float64)[query_ids]
        metrics[arm] = arm_metrics
    return metrics


def _summarize_group(pairs, bootstrap_repetitions, seed, include_bootstrap=False):
    matched = [pair for pair in pairs if pair["query_id"] >= 0]
    result = {
        "n_gt": len(pairs),
        "n_matched": len(matched),
        "n_unmatched": len(pairs) - len(matched),
        "n_images": len({pair["image_id"] for pair in pairs}),
        "n_eligible": sum(pair["eligible"] for pair in pairs),
        "n_exposed": sum(pair["exposed"] for pair in pairs),
        "mean_removed_mass": float(np.mean([pair["removed_mass"] for pair in matched])) if matched else None,
        "arm_means": {},
        "comparisons": {},
    }
    for arm in ARMS:
        result["arm_means"][arm] = {
            metric: float(np.mean([pair["metrics"][arm][metric] for pair in matched])) if matched else None
            for metric in (*EFFECT_METRICS, "first_query_relative_l2")
        }
    for comparison in COMPARISONS:
        result["comparisons"][comparison] = {}
        for metric in EFFECT_METRICS:
            values = np.asarray([pair["differences"][comparison][metric] for pair in matched])
            result["comparisons"][comparison][metric] = {
                "n_pairs": len(values),
                "mean": float(values.mean()) if len(values) else None,
                "improved_fraction": float(np.mean(values > 1e-6)) if len(values) else None,
                "worsened_fraction": float(np.mean(values < -1e-6)) if len(values) else None,
                "unchanged_fraction": float(np.mean(np.abs(values) <= 1e-6)) if len(values) else None,
            }
    if include_bootstrap:
        result["comparisons"]["neighbor_minus_background"]["final_iou"]["image_cluster_bootstrap"] = (
            image_cluster_bootstrap(
                [pair["image_id"] for pair in matched],
                [pair["differences"]["neighbor_minus_background"]["final_iou"] for pair in matched],
                repetitions=bootstrap_repetitions, seed=seed,
            )
        )
    return result


def analyze_records(records, bootstrap_repetitions=1000, seed=0):
    """Return JSON-ready summaries and one row per small GT, including unmatched GT."""
    pairs = []
    seen = set()
    coverage = {
        "n_images": 0, "n_duplicate_images": 0, "n_gt": 0, "n_queries": 0,
        "n_small_gt": 0, "n_matched_small_gt": 0, "n_unmatched_small_gt": 0,
        "n_eligible_queries": 0, "n_exposed_queries": 0,
    }
    eligible_doses, exposed_doses = [], []
    query_changes = {arm: {group: [] for group in ("exposed", "unexposed")} for arm in ARMS}
    for record in records:
        image_id = int(record["image_id"])
        if image_id in seen:
            coverage["n_duplicate_images"] += 1
            continue
        seen.add(image_id)
        area = _array(record["gt_area"], np.float64)
        small_indices = np.flatnonzero(area < 1024)
        query_ids = _array(record["fixed_query_ids"], np.int64)
        coarse_iou = _array(record["fixed_coarse_iou"], np.float64)
        eligible = _array(record["eligible"], bool)
        removed_mass = _array(record["removed_mass"], np.float64)
        exposed = removed_mass.sum(axis=(1, 2)) > 1e-8
        dose = removed_mass.sum(axis=2).mean(axis=1)
        expected_eligible = np.zeros_like(eligible)
        allowed_gt = (area < 1024) & (query_ids >= 0) & (coarse_iou >= 0.3)
        expected_eligible[query_ids[allowed_gt]] = True
        if not np.array_equal(expected_eligible, eligible) or np.any(exposed & ~eligible):
            raise ValueError(f"Image {image_id}: intervention eligibility violates the fixed protocol")
        eligible_doses.extend(dose[eligible].tolist())
        exposed_doses.extend(dose[exposed].tolist())
        for arm in ARMS:
            relative_l2 = _array(record["states"][arm]["first_query_relative_l2"], np.float64)
            query_changes[arm]["exposed"].extend(relative_l2[exposed].tolist())
            query_changes[arm]["unexposed"].extend(relative_l2[~exposed].tolist())
        matched_indices = small_indices[query_ids[small_indices] >= 0]
        arm_metrics = _metrics(record, matched_indices, query_ids[matched_indices])
        matched_rows = {int(gt_index): row for row, gt_index in enumerate(matched_indices)}
        gt_ids = _array(record["gt_ids"], np.int64)
        gt_labels = _array(record["gt_labels"], np.int64)
        for gt_index in small_indices:
            query_id = int(query_ids[gt_index])
            pair = {
                "image_id": image_id, "gt_index": int(gt_index), "gt_id": int(gt_ids[gt_index]),
                "gt_label": int(gt_labels[gt_index]), "gt_area": float(area[gt_index]),
                "query_id": query_id, "coarse_iou": float(coarse_iou[gt_index]),
                "eligible": bool(eligible[query_id]) if query_id >= 0 else False,
                "exposed": bool(exposed[query_id]) if query_id >= 0 else False,
                "removed_mass": float(dose[query_id]) if query_id >= 0 else 0.0,
                "metrics": None, "differences": None,
            }
            if query_id >= 0:
                row = matched_rows[int(gt_index)]
                pair["metrics"] = {
                    arm: {key: float(values[row]) for key, values in arm_metrics[arm].items()}
                    for arm in ARMS
                }
                pair["differences"] = {
                    comparison: {
                        metric: pair["metrics"][left][metric] - pair["metrics"][right][metric]
                        for metric in EFFECT_METRICS
                    }
                    for comparison, (left, right) in COMPARISONS.items()
                }
            pairs.append(pair)
        coverage["n_images"] += 1
        coverage["n_gt"] += len(area)
        coverage["n_queries"] += len(eligible)
        coverage["n_small_gt"] += len(small_indices)
        coverage["n_matched_small_gt"] += len(matched_indices)
        coverage["n_unmatched_small_gt"] += len(small_indices) - len(matched_indices)
        coverage["n_eligible_queries"] += int(eligible.sum())
        coverage["n_exposed_queries"] += int(exposed.sum())
    coverage["n_eligible_unexposed_queries"] = coverage["n_eligible_queries"] - coverage["n_exposed_queries"]
    coverage["n_unexposed_small_gt"] = coverage["n_small_gt"] - coverage["n_exposed_queries"]
    for numerator, denominator, key in (
        ("n_eligible_queries", "n_small_gt", "eligible_fraction_of_small_gt"),
        ("n_eligible_queries", "n_matched_small_gt", "eligible_fraction_of_matched_small_gt"),
        ("n_exposed_queries", "n_small_gt", "exposed_fraction_of_small_gt"),
        ("n_exposed_queries", "n_eligible_queries", "exposed_fraction_of_eligible"),
    ):
        coverage[key] = coverage[numerator] / coverage[denominator] if coverage[denominator] else None
    coverage["mean_removed_mass_eligible"] = float(np.mean(eligible_doses)) if eligible_doses else None
    coverage["mean_removed_mass_exposed"] = float(np.mean(exposed_doses)) if exposed_doses else None
    exposed_pairs = [pair for pair in pairs if pair["exposed"]]
    groups = {
        "all_small": pairs,
        "unexposed": [pair for pair in pairs if not pair["exposed"]],
        "exposed": exposed_pairs,
        "weak": [pair for pair in exposed_pairs if 0.3 <= pair["coarse_iou"] < 0.5],
        "good": [pair for pair in exposed_pairs if 0.5 <= pair["coarse_iou"] < 0.75],
        "very_good": [pair for pair in exposed_pairs if pair["coarse_iou"] >= 0.75],
        "baseline_good": [pair for pair in exposed_pairs
                          if pair["metrics"]["baseline"]["final_iou"] >= 0.5
                          and pair["metrics"]["baseline"]["final_top1_correct"] == 1.0],
    }
    summary = {
        "protocol": {
            "interpretation": "Offline GT-assisted oracle diagnosis; intervention AP is not a deployable method gain.",
            "pairing": "One fixed baseline coarse-box Hungarian query/GT match; never rematched across arms.",
            "small_gt": "Original GT area < 1024; unmatched small GT remain in coverage, with null metrics.",
            "grouping": "weak/good/very_good/baseline_good are restricted to actual exposure; unexposed includes unmatched GT.",
            "metric_denominator": "Matched GT count within each group; arm means and paired differences use identical pairs.",
            "exposed": "removed_mass.sum(heads, levels) > 1e-8",
            "dose": "Per query: removed_mass.sum(levels).mean(heads)",
            "change_threshold": 1e-6,
            "bootstrap": "Resample images containing group GT with replacement; sum sampled GT differences / sampled GT count.",
            "primary": "weak / neighbor_minus_background / final_iou",
            "deduplication": "Keep the first image occurrence in numeric rank order.",
        },
        "coverage": coverage,
        "first_query_change": {
            arm: {
                group: {
                    "n_queries": len(values),
                    "n_nonzero": int(np.count_nonzero(values)),
                    "mean_relative_l2": float(np.mean(values)) if values else None,
                    "max_relative_l2": float(np.max(values)) if values else None,
                }
                for group, values in by_group.items()
            }
            for arm, by_group in query_changes.items()
        },
        "groups": {
            name: _summarize_group(group, bootstrap_repetitions, seed,
                                   include_bootstrap=name in ("weak", "good", "baseline_good"))
            for name, group in groups.items()
        },
    }
    return summary, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = sorted(args.input_dir.glob("records_rank*.pt"),
                   key=lambda path: int(path.stem.removeprefix("records_rank")))
    if not paths:
        parser.error(f"No records_rank*.pt files in {args.input_dir}")

    def records():
        for path in paths:
            yield from torch.load(path, map_location="cpu", weights_only=False)

    summary, pairs = analyze_records(records())
    output_dir = args.output_dir or args.input_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
    with gzip.open(output_dir / "pairs.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(pairs, handle, ensure_ascii=False, allow_nan=False)
    print(json.dumps({"output_dir": str(output_dir), "coverage": summary["coverage"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
