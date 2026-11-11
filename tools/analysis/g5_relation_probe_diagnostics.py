"""Validate fixed relation gates with conservative labels, without retuning."""
import argparse
import json
from pathlib import Path

import numpy as np


def ratio(a, b):
    return float(a / b) if b else None


def analyze(evaluation_dir, labels_dir):
    evaluation_dir, labels_dir = Path(evaluation_dir), Path(labels_dir)
    result = {"definition": "Fixed training-side gates, no validation tuning. Precision excludes unknown endpoints, "
              "reported separately. Clear background is not final detector FP. Context means available evidence "
              "in the stated set, not necessarily the edge triggering a sequential penalty.", "groups": {}}
    for name in ("original", "old_supervision", "revised_supervision"):
        mode = evaluation_dir / f"relation_probe_{name}"
        gate = json.loads((mode / "metrics.json").read_text())["gate"]
        records = json.loads((mode / "per_image_replacements.json").read_text())
        totals = {key: dict(known=0, positive=0, accepted_known=0, tp=0, fp=0,
                            accepted_unknown=0, unknown=0)
                  for key in ("all", "unselected_to_original", "selected_to_original")}
        contexts = {key: dict(candidate_count=0, with_context=0, unselected_count=0,
                              unselected_with_context=0, all_zero_images=0, unselected_zero_images=0)
                    for key in ("original", "representative", "final")}
        for record in records:
            image_id = record["image_id"]
            with np.load(evaluation_dir / "candidate_cache" / f"{image_id}.npz") as d:
                neighbors = d["neighbor_indices"].astype(np.int64)
                valid = d["neighbor_valid"].astype(bool)
                count = len(neighbors)
                valid &= neighbors != np.arange(count)[:, None]
                sets = {"original": d["original_indices"], "representative": d["reranked_indices"],
                        "final": np.asarray(record["selected_indices"])}
            with np.load(labels_dir / f"{image_id}.npz") as d:
                owner = d["relation_owner"]
            with np.load(mode / "relation_predictions" / f"{image_id}.npz") as d:
                probability = d["relation_probabilities"]
                ref = d["reference_trusted"]
            neighbor_owner = owner[neighbors]
            known = (owner[:, None] != -2) & (neighbor_owner != -2)
            positive = (owner[:, None] >= 0) & (neighbor_owner >= 0) & (owner[:, None] == neighbor_owner)
            accepted = valid & ref[neighbors]
            if gate["enabled"]:
                accepted &= probability >= gate["relation_threshold"]
            else:
                accepted[:] = False
            masks = {"all": valid,
                     "unselected_to_original": valid & (np.arange(count)[:, None] >= 300) & (neighbors < 300),
                     "selected_to_original": valid & (np.arange(count)[:, None] < 300) & (neighbors < 300)}
            for key, mask in masks.items():
                total = totals[key]
                for field, condition in (("known", known), ("unknown", ~known),
                                         ("positive", known & positive),
                                         ("accepted_known", known & accepted),
                                         ("tp", known & accepted & positive),
                                         ("fp", known & accepted & ~positive),
                                         ("accepted_unknown", ~known & accepted)):
                    total[field] += int((mask & condition).sum())
            for key, indices in sets.items():
                selected = np.zeros(count, dtype=bool)
                selected[indices] = True
                visible = (accepted & selected[neighbors]).any(-1)
                total = contexts[key]
                total["candidate_count"] += count
                total["with_context"] += int(visible.sum())
                total["unselected_count"] += int((~selected).sum())
                total["unselected_with_context"] += int((visible & ~selected).sum())
                total["all_zero_images"] += int(not visible.any())
                total["unselected_zero_images"] += int(not (visible & ~selected).any())
        for total in totals.values():
            total.update(precision=ratio(total["tp"], total["accepted_known"]),
                         recall=ratio(total["tp"], total["positive"]),
                         unknown_fraction_of_accepted=ratio(total["accepted_unknown"],
                                                           total["accepted_known"] + total["accepted_unknown"]))
        for total in contexts.values():
            total.update(context_rate=ratio(total["with_context"], total["candidate_count"]),
                         unselected_context_rate=ratio(total["unselected_with_context"], total["unselected_count"]))
        result["groups"][name] = {"image_count": len(records), "gate": gate, "edges": totals, "contexts": contexts}
    (evaluation_dir / "relation_probe_diagnostics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.evaluation_dir, args.labels_dir)
