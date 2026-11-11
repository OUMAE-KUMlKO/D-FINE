#!/usr/bin/env python3
"""Prepare independent raw-ignore masks for geometric coverage supervision."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

try:
    from .analysis import g5_coverage_value as core
    from .prepare_g5_relation_labels import RAW_DATA, _corners, read_ignore_boxes
except ImportError:
    from analysis import g5_coverage_value as core
    from prepare_g5_relation_labels import RAW_DATA, _corners, read_ignore_boxes


def coverage_validity(boxes, gt_boxes, relation_owner, ignore_boxes):
    """Compare old relation-based and new raw-ignore coverage masks on CPU."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    ignore_boxes = np.asarray(ignore_boxes, dtype=np.float64).reshape(-1, 4)
    relation_owner = np.asarray(relation_owner, dtype=np.int64)
    if relation_owner.shape != (len(boxes),):
        raise ValueError("Expected one relation owner per candidate")
    ignored_overlap = np.zeros(len(boxes), dtype=bool)
    if len(ignore_boxes):
        lower, upper = _corners(boxes)
        ignore_lower, ignore_upper = _corners(ignore_boxes)
        ignored_overlap = (np.minimum(upper[:, None], ignore_upper[None])
                           > np.maximum(lower[:, None], ignore_lower[None])).all(-1).any(-1)
    owner = core.coverage_owner(torch.as_tensor(boxes, dtype=torch.float32),
                                torch.as_tensor(np.asarray(gt_boxes).reshape(-1, 4),
                                                dtype=torch.float32), threshold=.5).numpy()
    covered = owner >= 0
    return {"ignored_overlap": ignored_overlap, "coverage_owner": owner,
            "old_valid": (relation_owner != -2) | covered,
            "new_valid": covered | ~ignored_overlap}


def prepare_labels(cache_root, relation_labels_root, output_dir, raw_dir, annotation_json=None):
    cache_root, relation_labels_root = Path(cache_root), Path(relation_labels_root)
    output_dir, raw_dir = Path(output_dir), Path(raw_dir)
    split_path = cache_root / "split.json"
    split = json.loads(split_path.read_text())
    annotation_json = Path(annotation_json or split["source_annotation"])
    images = {int(item["id"]): item for item in json.loads(annotation_json.read_text())["images"]}
    groups = {"fit": [int(value) for value in split["fit_ids"]],
              "calibration": [int(value) for value in split["calibration_ids"]]}
    all_ids = groups["fit"] + groups["calibration"]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Fit and calibration IDs must be unique")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, image_ids in groups.items():
        counts = dict.fromkeys(("image_count", "candidate_count", "raw_ignore_box_count",
                                "coverage_owned", "ignored_overlap", "old_valid", "new_valid",
                                "newly_valid", "newly_ignored"), 0)
        for image_id in image_ids:
            metadata = images[image_id]
            raw_path = raw_dir / (Path(metadata["file_name"]).stem + ".txt")
            ignored = read_ignore_boxes(raw_path, metadata["width"], metadata["height"])
            with np.load(cache_root / "cache" / f"{image_id}.npz", allow_pickle=False) as cache:
                if "image_id" in cache and int(cache["image_id"]) != image_id:
                    raise ValueError("Cached image ID does not match its filename")
                with np.load(relation_labels_root / f"{image_id}.npz", allow_pickle=False) as labels:
                    values = coverage_validity(cache["boxes"], cache["gt_boxes"],
                                               labels["relation_owner"], ignored)
            old, new = values["old_valid"], values["new_valid"]
            counts["image_count"] += 1
            counts["candidate_count"] += len(old)
            counts["raw_ignore_box_count"] += len(ignored)
            counts["coverage_owned"] += int((values["coverage_owner"] >= 0).sum())
            counts["ignored_overlap"] += int(values["ignored_overlap"].sum())
            counts["old_valid"] += int(old.sum())
            counts["new_valid"] += int(new.sum())
            counts["newly_valid"] += int((~old & new).sum())
            counts["newly_ignored"] += int((old & ~new).sum())
            np.savez_compressed(output_dir / f"{image_id}.npz", image_id=np.int64(image_id),
                                ignored_overlap=values["ignored_overlap"])
            if counts["image_count"] % 256 == 0:
                print(f"{name}: prepared {counts['image_count']}/{len(image_ids)}", flush=True)
        summary[name] = counts
    summary["total"] = {key: summary["fit"][key] + summary["calibration"][key]
                        for key in summary["fit"]}
    report = {
        "cache_root": str(cache_root.resolve()),
        "split_json": str(split_path.resolve()),
        "annotation_json": str(annotation_json.resolve()),
        "raw_annotation_dir": str(raw_dir.resolve()),
        "relation_labels_root": str(relation_labels_root.resolve()),
        "output_dir": str(output_dir.resolve()),
        "ignore_rule": "Raw score=0 or category=0/11 with positive width and height; "
                       "candidate cxcywh rectangle has positive-area intersection.",
        "coverage_rule": "core.coverage_owner with maximum GT IoU >= 0.5, independent of category.",
        "old_valid_rule": "(relation_owner != -2) | (coverage_owner >= 0)",
        "new_valid_rule": "(coverage_owner >= 0) | ~ignored_overlap",
        "summary": summary,
    }
    (output_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--relation-labels-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA / "VisDrone2019-DET-train/annotations")
    parser.add_argument("--annotation-json", type=Path,
                        help="COCO image metadata; defaults to split.json source_annotation")
    args = parser.parse_args()
    report = prepare_labels(args.cache_root, args.relation_labels_root, args.output_dir,
                            args.raw_dir, args.annotation_json)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
