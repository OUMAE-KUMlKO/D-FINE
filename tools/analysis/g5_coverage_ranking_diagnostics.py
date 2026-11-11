#!/usr/bin/env python3
"""Measure unseen-instance ranking on the fixed training-side calibration split.

Candidate ranking uses only the value head's predictions. GT is consulted
after ranking to count coverage; this script neither trains nor tunes policy.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

# Also support direct execution from a frozen experiment's source directory.
TOOLS_ROOT = Path(__file__).resolve().parents[1]
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))
from train_g5_coverage_value import CoverageCache, detached_pool
from analysis.g5_coverage_value import (
    CoverageValueHead, prepare_coverage_pool, coverage_features, redundant_candidates,
)
from analysis.g5_relation_probe import RelationProbeHead


TOPK = (1, 8, 32, 128)


def _empty_report():
    return {
        "images": 0, "outside_candidates": 0,
        "images_with_novel_gt": 0, "images_with_novel_gt_and_removable_slot": 0,
        "available_novel_gt": 0, "novel_candidates": 0, "groups": {},
        "topk": {str(k): {key: 0 for key in (
            "candidate_count", "novel_candidates", "novel_gt", "images_with_novel",
            "covered_candidates", "nonhit_candidates", "nonhit_unknown")}
            for k in TOPK},
    }


def _accumulate_image(report, owner, prediction, loss_valid, removable, num_queries):
    """GT labels describe the predicted ordering; they never restrict that ordering."""
    known = np.unique(owner[:num_queries][owner[:num_queries] >= 0])
    outside_owner = owner[num_queries:]
    score = prediction[num_queries:].astype(np.float64, copy=False)
    if not np.isfinite(score).all():
        raise RuntimeError("Nonfinite value predictions")
    novel = (outside_owner >= 0) & ~np.isin(outside_owner, known)
    covered = (outside_owner >= 0) & ~novel
    nonhit = outside_owner < 0
    unknown = nonhit & ~loss_valid[num_queries:]
    available = len(np.unique(outside_owner[novel]))
    report["images"] += 1
    report["outside_candidates"] += len(score)
    report["images_with_novel_gt"] += int(available > 0)
    report["images_with_novel_gt_and_removable_slot"] += int(available > 0 and removable)
    report["available_novel_gt"] += available
    report["novel_candidates"] += int(novel.sum())
    for name, mask in (("novel", novel), ("covered", covered), ("nonhit", nonhit),
                       ("nonhit_unknown", unknown)):
        group = report["groups"].setdefault(name, {"count": 0, "sum": 0., "sum_square": 0.})
        group["count"] += int(mask.sum())
        group["sum"] += float(score[mask].sum())
        group["sum_square"] += float(np.square(score[mask]).sum())
    # Stable pool order resolves ties; no owner/validity filtering is applied.
    ranked = np.argsort(-score, kind="stable")
    for k in TOPK:
        indices = ranked[:k]
        group = report["topk"][str(k)]
        group["candidate_count"] += len(indices)
        group["novel_candidates"] += int(novel[indices].sum())
        group["novel_gt"] += len(np.unique(outside_owner[indices][novel[indices]]))
        group["images_with_novel"] += int(novel[indices].any())
        group["covered_candidates"] += int(covered[indices].sum())
        group["nonhit_candidates"] += int(nonhit[indices].sum())
        group["nonhit_unknown"] += int(unknown[indices].sum())


def run(args):
    device = torch.device(args.device)
    split = json.loads((args.cache_root / "split.json").read_text())
    calibration_ids = [int(image_id) for image_id in split["calibration_ids"]]
    if not calibration_ids or len(set(calibration_ids)) != len(calibration_ids):
        raise ValueError("Expected unique, nonempty calibration image IDs")
    if set(calibration_ids) & set(split.get("fit_ids", [])) or split.get("validation_used", False):
        raise ValueError("Expected the fixed training-side calibration split, separate from fit images")
    checkpoint = torch.load(args.value_checkpoint, map_location="cpu", weights_only=False)
    coverage_labels_root = checkpoint.get("protocol", {}).get("coverage_labels_root")
    coverage_labels_root = Path(coverage_labels_root) if coverage_labels_root else None
    relation_path = Path(checkpoint["relation_checkpoint"]).resolve(strict=True)
    relation_checkpoint = torch.load(relation_path, map_location="cpu", weights_only=False)
    gate = checkpoint["relation_gate"]
    if gate != relation_checkpoint["gate"]:
        raise ValueError("Value checkpoint and frozen relation checkpoint gates disagree")
    head = CoverageValueHead().to(device).eval()
    head.load_state_dict(checkpoint["state_dict"], strict=True)
    relation = RelationProbeHead().to(device).eval()
    relation.load_state_dict(relation_checkpoint["state_dict"], strict=True)
    loader = torch.utils.data.DataLoader(
        CoverageCache(args.cache_root, args.labels_root, calibration_ids,
                      coverage_labels_root=coverage_labels_root),
        batch_size=args.batch_size, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    report = _empty_report()
    started = time.perf_counter()
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        for batch in loader:
            pool = prepare_coverage_pool(detached_pool(batch, device), relation, gate)
            if not 0 < args.num_queries < pool["state"].shape[1]:
                raise ValueError("num_queries must leave at least one outside candidate")
            selected = torch.zeros(pool["state"].shape[:2], dtype=torch.bool, device=device)
            selected[:, :args.num_queries] = True
            prediction = head(coverage_features(pool, selected)).cpu().numpy()
            removable = redundant_candidates(pool, selected).any(1).cpu().numpy()
            for owner, score, valid, can_remove in zip(
                batch["coverage_owner"].numpy(), prediction, batch["loss_valid"].numpy(), removable
            ):
                _accumulate_image(report, owner, score, valid, can_remove, args.num_queries)
    for group in report["groups"].values():
        count = group["count"]
        mean = group["sum"] / count if count else None
        group["mean_prediction"] = mean
        group["std_prediction"] = float(np.sqrt(max(0., group["sum_square"] / count - mean**2))) if count else None
    for group in report["topk"].values():
        group["novel_candidate_precision"] = (group["novel_candidates"] / group["candidate_count"]
                                               if group["candidate_count"] else None)
        group["available_novel_gt_recall"] = (group["novel_gt"] / report["available_novel_gt"]
                                              if report["available_novel_gt"] else None)
    report.update(
        cache_root=str(args.cache_root.resolve()), labels_root=str(args.labels_root.resolve()),
        coverage_labels_root=str(coverage_labels_root.resolve()) if coverage_labels_root else None,
        loss_valid_source="coverage_labels.ignored_overlap" if coverage_labels_root else "relation_labels.relation_owner",
        loss_valid_definition="(coverage_owner >= 0) | ~ignored_overlap" if coverage_labels_root
                              else "(coverage_owner >= 0) | (relation_owner != -2)",
        value_checkpoint=str(args.value_checkpoint.resolve()),
        relation_checkpoint=str(relation_path), relation_gate=gate,
        calibration_image_ids=calibration_ids, num_queries=args.num_queries,
        device=str(device), batch_size=args.batch_size, precision="float32",
        elapsed_seconds=time.perf_counter() - started,
        definition="Training-side calibration only. Original pool-prefix query context; rank all outside "
                   "candidates by predicted value with stable ties. Single maximum-IoU GT owner at IoU>=0.5. "
                   "Novel means the owner is not covered by the original set; covered means it is already covered. "
                   "Nonhit means IoU<0.5, not necessarily background. nonhit_unknown is its loss_valid=false "
                   "subset, ignored by the current supervision. GT is only used after prediction for diagnostics. "
                   "No validation access, policy tuning, or GT-based candidate filtering.",
        aggregation="Counts sum over images. Distinct novel GT are counted once per image. "
                    "Precision denominator is the actual number of ranked candidates, supporting pools smaller "
                    "than K in synthetic checks; recall denominator is all available novel GT in the outside pool. "
                    "Value-head sigmoid scores are not assumed to be calibrated probabilities.",
    )
    if report["images"] != len(calibration_ids):
        raise RuntimeError("Incomplete calibration split")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", required=True, type=Path)
    parser.add_argument("--labels-root", required=True, type=Path,
                        help="Directory directly containing labels/train/{image_id}.npz files")
    parser.add_argument("--value-checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-queries", type=int, default=300)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch-size must be positive and num-workers nonnegative")
    result = run(args)
    print(json.dumps({"images": result["images"], "available_novel_gt": result["available_novel_gt"],
                      "top32": result["topk"]["32"], "output": str(args.output)}, indent=2))
