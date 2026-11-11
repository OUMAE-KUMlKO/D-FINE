"""CPU-only diagnostics of cached pre-decoder candidate replacements."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

try:
    from .g5_query_geometry import pairwise_iou
except ImportError:  # Direct script execution, including a frozen snapshot.
    from g5_query_geometry import pairwise_iou


THRESHOLDS = (0.3, 0.5, 0.75)
GROUPS = ("pool", "original", "reranked", "kept", "incoming", "outgoing")
MODES = ("geometry", "class_aware")


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _moments(values):
    values = np.asarray(values, dtype=np.float64)
    return {"count": int(values.size), "sum": float(values.sum()),
            "squared_sum": float(np.square(values).sum())}


def _sigmoid(values):
    return np.exp(-np.logaddexp(0, -np.asarray(values, dtype=np.float64)))


def _coverage(covered, sizes):
    return {name: {"gt_count": int(mask.sum()),
                   "covered_gt_count": int(np.count_nonzero(covered & mask))}
            for name, mask in sizes.items()}


def _relation(indices, best, owner, kept_covered, threshold):
    matched = best[indices] >= threshold
    assigned = owner[indices][matched]
    shared = int(np.count_nonzero(kept_covered[assigned]))
    return {"candidate_count": len(indices), "matched_candidate_count": int(matched.sum()),
            "shared_covered_count": shared,
            "exclusive_target_count": int(matched.sum()) - shared,
            "no_hit_count": int((~matched).sum())}


def _analyze_image(cache):
    boxes = np.asarray(cache["boxes"], dtype=np.float64)
    gt = np.asarray(cache["gt_boxes"], dtype=np.float64)
    logits = np.asarray(cache["logits"], dtype=np.float64)
    labels = np.asarray(cache["gt_labels"], dtype=np.int64)
    areas = np.asarray(cache["gt_area"], dtype=np.float64)
    targets = np.asarray(cache["representative_targets"], dtype=bool)
    rep = np.asarray(cache["representative_logits"], dtype=np.float64)
    score = np.asarray(cache["score"], dtype=np.float64)
    pool_ids = np.asarray(cache["pool_ids"])
    n, g = len(boxes), len(gt)
    if boxes.shape != (n, 4) or gt.shape != (g, 4):
        raise ValueError("boxes and gt_boxes must have shape [N,4] and [G,4]")
    if logits.ndim != 2 or logits.shape[0] != n or logits.shape[1] == 0:
        raise ValueError("logits must have shape [N,C], with C > 0")
    if any(value.shape != (n,) for value in (targets, rep, score, pool_ids)):
        raise ValueError("candidate fields must contain one entry per pool candidate")
    if labels.shape != (g,) or areas.shape != (g,) or len(np.unique(pool_ids)) != n:
        raise ValueError("GT fields must match GT count and pool IDs must be unique")
    if np.any(labels < 0) or np.any(labels >= logits.shape[1]):
        raise ValueError("gt_labels contain an out-of-range class")
    if not all(np.isfinite(value).all() for value in (logits, rep, score, areas)):
        raise ValueError("logits, representative logits, scores and GT areas must be finite")
    selections = {}
    for name in ("original", "reranked"):
        indices = np.asarray(cache[f"{name}_indices"], dtype=np.int64)
        if (indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= n)
                or len(np.unique(indices)) != len(indices)):
            raise ValueError(f"{name}_indices must be unique local pool indices")
        selections[name] = indices
    original, reranked = selections["original"], selections["reranked"]
    if len(original) != len(reranked):
        raise ValueError("original and reranked selections must have equal sizes")
    selections.update(pool=np.arange(n), kept=np.intersect1d(original, reranked),
                      incoming=np.setdiff1d(reranked, original),
                      outgoing=np.setdiff1d(original, reranked))
    sizes = {"all": np.ones(g, dtype=bool), "small": areas < 32**2,
             "medium": (areas >= 32**2) & (areas < 96**2), "large": areas >= 96**2}
    iou = pairwise_iou(boxes, gt)
    predicted = logits.argmax(axis=1)
    class_iou = np.where(predicted[:, None] == labels[None, :], iou, 0)
    matrices = {"geometry": iou, "class_aware": class_iou}
    owners = {mode: matrix.argmax(axis=1) if g else np.full(n, -1, dtype=np.int64)
              for mode, matrix in matrices.items()}
    best = {mode: matrix.max(axis=1) if g else np.zeros(n)
            for mode, matrix in matrices.items()}
    nearest_correct = predicted == labels[owners["geometry"]] if g else np.zeros(n, dtype=bool)
    max_class = logits.max(axis=1)
    scores = {"max_class_logit": max_class, "max_class_probability": _sigmoid(max_class),
              "representative_logit": rep, "representative_probability": _sigmoid(rep),
              "rerank_score": score}
    scale = _ratio(0.5 * float(np.std(rep)), float(np.std(max_class))) if n else None
    result = {"image_count": 1, "gt_count": g, "groups": {}, "swaps": {},
              "score_scale": {"valid_image_count": int(scale is not None),
                              "undefined_image_count": int(scale is None),
                              "ratios": [] if scale is None else [scale]}}
    covered = {}
    for name in GROUPS:
        indices = selections[name]
        group = {"candidate_count": len(indices),
                 "best_iou_sum": float(best["geometry"][indices].sum()),
                 "scores": {key: _moments(value[indices]) for key, value in scores.items()},
                 "representative_target_count": int(targets[indices].sum()), "thresholds": {}}
        for threshold in THRESHOLDS:
            key = str(threshold)
            geom_hit = best["geometry"][indices] >= threshold
            aware_hit = best["class_aware"][indices] >= threshold
            selected_targets = targets[indices]
            metrics = {"nearest_gt_class_correct_count": int(np.count_nonzero(geom_hit & nearest_correct[indices])),
                       "nearest_gt_class_accuracy_denominator": int(geom_hit.sum()),
                       "representative_targets": {
                           "target_count": int(selected_targets.sum()),
                           "geometry_hit_count": int(np.count_nonzero(selected_targets & geom_hit)),
                           "class_aware_hit_count": int(np.count_nonzero(selected_targets & aware_hit))}}
            for mode in MODES:
                hit = best[mode][indices] >= threshold
                owned_count = len(np.unique(owners[mode][indices][hit]))
                union = np.any(matrices[mode][indices] >= threshold, axis=0)
                covered[name, key, mode] = union
                metrics[mode] = {"hit_count": int(hit.sum()),
                                 "assigned_gt_count": owned_count,
                                 "duplicate_slot_count": int(hit.sum()) - owned_count,
                                 "coverage": _coverage(union, sizes)}
            group["thresholds"][key] = metrics
        result["groups"][name] = group
    for threshold in THRESHOLDS:
        key = str(threshold)
        result["swaps"][key] = {}
        for mode in MODES:
            old, new = covered["original", key, mode], covered["reranked", key, mode]
            changes = {}
            for name, mask in sizes.items():
                changes[name] = {"gt_count": int(mask.sum()),
                                 "original_covered_gt_count": int(np.count_nonzero(old & mask)),
                                 "reranked_covered_gt_count": int(np.count_nonzero(new & mask)),
                                 "gained_gt_count": int(np.count_nonzero(~old & new & mask)),
                                 "lost_gt_count": int(np.count_nonzero(old & ~new & mask)),
                                 "retained_gt_count": int(np.count_nonzero(old & new & mask))}
            result["swaps"][key][mode] = {
                "coverage_change": changes,
                **{name: _relation(selections[name], best[mode], owners[mode],
                                   covered["kept", key, mode], threshold)
                   for name in ("incoming", "outgoing")}}
    return result


def _merge(total, result):
    for key, value in result.items():
        if key not in total:
            total[key] = copy.deepcopy(value)
        elif isinstance(value, dict):
            _merge(total[key], value)
        elif isinstance(value, list):
            total[key].extend(value)
        else:
            total[key] += value


def _finalize(raw):
    result = copy.deepcopy(raw)
    for group in result["groups"].values():
        count = group["candidate_count"]
        group["best_iou_mean"] = _ratio(group.pop("best_iou_sum"), count)
        group["representative_target_rate"] = _ratio(group["representative_target_count"], count)
        for moment in group["scores"].values():
            mean = _ratio(moment.pop("sum"), moment["count"])
            square = _ratio(moment.pop("squared_sum"), moment["count"])
            moment.update(mean=mean, std=None if mean is None else float(np.sqrt(max(0, square - mean**2))))
        for metric in group["thresholds"].values():
            metric["nearest_gt_class_accuracy"] = _ratio(
                metric["nearest_gt_class_correct_count"], metric["nearest_gt_class_accuracy_denominator"])
            targets = metric["representative_targets"]
            for mode in MODES:
                targets[f"{mode}_hit_rate"] = _ratio(targets[f"{mode}_hit_count"], targets["target_count"])
                quality = metric[mode]
                quality["matched_candidate_count"] = quality["hit_count"]
                quality["unmatched_candidate_count"] = count - quality["hit_count"]
                quality["hit_rate"] = _ratio(quality["hit_count"], count)
                quality["duplicate_slot_rate_of_matched"] = _ratio(quality["duplicate_slot_count"], quality["hit_count"])
                for coverage in quality["coverage"].values():
                    coverage["coverage_rate"] = _ratio(coverage["covered_gt_count"], coverage["gt_count"])
    for threshold in result["swaps"].values():
        for mode in threshold.values():
            for change in mode["coverage_change"].values():
                change["net_covered_gt_change"] = change["gained_gt_count"] - change["lost_gt_count"]
                change["gained_rate_of_gt"] = _ratio(change["gained_gt_count"], change["gt_count"])
                change["lost_rate_of_original_coverage"] = _ratio(change["lost_gt_count"], change["original_covered_gt_count"])
            for name in ("incoming", "outgoing"):
                relation = mode[name]
                relation["shared_covered_rate_of_matched"] = _ratio(relation["shared_covered_count"], relation["matched_candidate_count"])
                relation["exclusive_target_rate_of_matched"] = _ratio(relation["exclusive_target_count"], relation["matched_candidate_count"])
                relation["no_hit_rate"] = _ratio(relation["no_hit_count"], relation["candidate_count"])
    scale = result["score_scale"]
    ratios = scale.pop("ratios")
    scale["per_image_ratio_mean"] = float(np.mean(ratios)) if ratios else None
    scale["per_image_ratio_median"] = float(np.median(ratios)) if ratios else None
    return result


def analyze_cache(cache_dir: str | Path, output_dir: str | Path) -> dict:
    """Aggregate immediate per-image NPZ files; write summary.json and per_image.jsonl.

    Selection indices are local pool row indices. Counts are micro-aggregated;
    std is the population standard deviation. Undefined means/rates are null.
    """
    files = sorted(Path(cache_dir).glob("*.npz"))
    if not files:
        raise ValueError(f"no NPZ caches found in {cache_dir}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    total = {}
    with (output_dir / "per_image.jsonl").open("w", encoding="utf-8") as stream:
        for path in files:
            with np.load(path, allow_pickle=False) as cache:
                raw = _analyze_image(cache)
                image_id = cache["image_id"].item()
            _merge(total, raw)
            per_image = _finalize(raw)
            per_image.update(image_id=image_id, cache_file=path.name)
            stream.write(json.dumps(per_image, allow_nan=False, ensure_ascii=False) + "\n")
    report = _finalize(total)
    report["definitions"] = {
        "scope": "Decoder前粗框与类别诊断；命中、重复槽位不是最终检测AP或FP。",
        "aggregation": "Counts summed across images; rates are micro averages. Per-image score-scale ratios use mean/median across defined images.",
        "units": "Counts are candidates or GT instances as named; rates, probabilities and IoU are fractions [0,1]; std uses ddof=0.",
        "groups": "pool=all cached candidates; kept=intersection; incoming=reranked-original; outgoing=original-reranked.",
        "hit_rate": "hit_count / group candidate_count; class-aware hit permits any same-predicted-class GT above IoU threshold.",
        "nearest_gt_class_accuracy": "Class correct for highest-IoU GT / geometry-hit candidates. Tied IoU uses first GT row.",
        "coverage": "Union of all qualifying candidate-GT edges; covered_gt_count / gt_count, separately for all/small/medium/large.",
        "duplicate_slots": "matched_candidate_count=hit_count=assigned_gt_count+duplicate_slot_count; matched+unmatched=group candidate_count. One owner per hit candidate: best IoU GT, or best same-predicted-class GT for class-aware. Unique owners summed per image, distinct from union coverage.",
        "shared_covered": "Incoming/outgoing candidate's single owner is union-covered by kept at this threshold/mode. Counts are candidates; exclusive_target means matched but owner not covered by kept; no_hit means no qualifying owner.",
        "representative_targets": "Cached current criterion geometry representative bool labels. Group count/rate uses all group candidates; representative target hit rates use target_count.",
        "size": "Original-image GT pixel area: small<32^2; medium 32^2<=area<96^2; large>=96^2.",
        "scores": "Max class logit and sigmoid probability; representative logit and sigmoid probability; cached rerank score. Means/std use all candidates in each group across images.",
        "score_scale": "For each pool, std(0.5*representative_logits)/std(max_class_logit). Zero class std gives undefined ratio; excluded from mean/median and counted.",
        "undefined": "Empty-denominator rates/means/std are null; candidates in images without GT have best IoU 0.",
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    report = analyze_cache(args.cache_dir, args.output_dir)
    print(json.dumps({"image_count": report["image_count"], "gt_count": report["gt_count"],
                      "summary": str(Path(args.output_dir) / "summary.json")}))


if __name__ == "__main__":
    main()
