"""Offline accuracy and neighborhood visibility of a frozen same-instance head."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _distribution(values):
    return {
        "count": int(values.size), "mean": float(values.mean()) if values.size else None,
        "quantiles": {str(q): float(np.quantile(values, q)) if values.size else None
                      for q in (.1, .5, .9)},
    }


def _image_values(cache):
    owner = np.asarray(cache["owner"], dtype=np.int64)
    neighbors = np.asarray(cache["neighbor_indices"], dtype=np.int64)
    valid = np.asarray(cache["neighbor_valid"], dtype=bool)
    logits = np.asarray(cache["relation_logits"], dtype=np.float64)
    selected = np.asarray(cache["reranked_indices"], dtype=np.int64)
    n = len(owner)
    if owner.shape != (n,) or neighbors.ndim != 2 or neighbors.shape[0] != n:
        raise ValueError("Expected owner[N] and neighbor_indices[N,K]")
    if valid.shape != neighbors.shape or logits.shape != neighbors.shape:
        raise ValueError("Relation logits, indices and masks must have matching shapes")
    if np.any((neighbors[valid] < 0) | (neighbors[valid] >= n)):
        raise ValueError("A valid neighbor index is outside the candidate pool")
    if selected.ndim != 1 or np.any((selected < 0) | (selected >= n)):
        raise ValueError("Selected indices must be a vector of pool indices")
    if len(np.unique(selected)) != len(selected) or not np.isfinite(logits[valid]).all():
        raise ValueError("Selections must be unique and valid relation logits finite")
    neighbors = np.where(valid, neighbors, 0)
    neighbor_owner = owner[neighbors]
    eligible = valid & (owner[:, None] >= 0) & (neighbor_owner >= 0)
    same = neighbor_owner == owner[:, None]
    probabilities = np.exp(-np.logaddexp(0, -logits[eligible]))

    selected_mask = np.zeros(n, dtype=bool)
    selected_mask[selected] = True
    ids, counts = np.unique(owner[selected][owner[selected] >= 0], return_counts=True)
    counts_by_owner = dict(zip(ids.tolist(), counts.tolist()))
    selected_count = np.array([counts_by_owner.get(int(g), 0) for g in owner])
    visible = (valid & selected_mask[neighbors] & same
               & (neighbors != np.arange(n)[:, None])).any(1)
    masks = {
        "unselected_with_selected_same_owner": ~selected_mask & (owner >= 0) & (selected_count > 0),
        "selected_with_other_selected_same_owner": selected_mask & (owner >= 0) & (selected_count > 1),
    }
    visibility = {name: {"candidate_count": int(mask.sum()),
                         "visible_count": int((visible & mask).sum())}
                  for name, mask in masks.items()}
    return probabilities, same[eligible], int(valid.sum()), visibility


def analyze_relations(cache_dir, output_dir):
    """Use GT owner labels for diagnostics only; never produce selection indices."""
    files = sorted(Path(cache_dir).glob("*.npz"))
    if not files:
        raise ValueError(f"No NPZ relation caches found in {cache_dir}")
    probabilities, labels, visibility = [], [], {}
    valid_count = 0
    for path in files:
        with np.load(path, allow_pickle=False) as cache:
            scores, same, count, image_visibility = _image_values(cache)
        probabilities.append(scores)
        labels.append(same)
        valid_count += count
        for name, values in image_visibility.items():
            total = visibility.setdefault(name, {"candidate_count": 0, "visible_count": 0})
            for key, value in values.items():
                total[key] += value
    probabilities, labels = np.concatenate(probabilities), np.concatenate(labels)
    same_count, different_count = int(labels.sum()), int((~labels).sum())
    thresholds = {}
    for threshold in (.5, .75, .9):
        prediction = probabilities >= threshold
        true_positive = int((prediction & labels).sum())
        false_positive = int((prediction & ~labels).sum())
        thresholds[str(threshold)] = {
            "true_positive_count": true_positive, "false_positive_count": false_positive,
            "false_negative_count": same_count - true_positive,
            "true_negative_count": different_count - false_positive,
            "precision": _ratio(true_positive, true_positive + false_positive),
            "recall": _ratio(true_positive, same_count),
            "false_positive_rate": _ratio(false_positive, different_count),
        }
    auc = None
    if same_count and different_count:
        ranks = rankdata(probabilities, method="average")
        auc = float((ranks[labels].sum() - same_count * (same_count + 1) / 2)
                    / (same_count * different_count))
    for values in visibility.values():
        values["invisible_count"] = values["candidate_count"] - values["visible_count"]
        values["visibility_rate"] = _ratio(values["visible_count"], values["candidate_count"])
    report = {
        "image_count": len(files),
        "definition": "Directed valid edges with both GT owners >=0; ambiguous/background owners excluded. "
                      "Raw edge counts, not GT-balanced loss weights. GT used only for offline diagnosis.",
        "visibility_definition": "Candidate-level visibility in each candidate's directed K-neighbor list; "
                                 "selected set is representative rerank; self-neighbors do not count.",
        "edges": {"valid_neighbor_count": valid_count, "eligible_count": len(labels),
                  "excluded_owner_count": valid_count - len(labels),
                  "same_instance_count": same_count, "different_instance_count": different_count},
        "probabilities": {"same_instance": _distribution(probabilities[labels]),
                          "different_instance": _distribution(probabilities[~labels])},
        "thresholds": thresholds, "roc_auc": auc, "visibility": visibility,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    analyze_relations(args.cache_dir, args.output_dir)
