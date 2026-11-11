#!/usr/bin/env python3
"""Separate clear background from unknown relation endpoints using raw annotations."""

import argparse
import json
from pathlib import Path

import numpy as np


ARCHIVE_ANNOTATIONS = Path("/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_ddf_off_seed0_ap28.5186/annotations")
RAW_DATA = Path("/home/zzy/datasets/visdrone")


def read_ignore_boxes(path, width, height):
    """Read raw VisDrone xywh,score,category rows and return normalized cxcywh."""
    boxes = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        columns = [float(value.strip()) for value in line.split(",") if value.strip()]
        if len(columns) != 8:
            raise ValueError(f"Expected eight VisDrone annotation columns: {path}")
        x, y, w, h, score, category = columns[:6]
        if (score == 0 or category in (0, 11)) and w > 0 and h > 0:
            boxes.append([(x + w / 2) / width, (y + h / 2) / height, w / width, h / height])
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


def _corners(boxes):
    return boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2


def classify_relation_owner(boxes, owner, gt_boxes, ignore_boxes):
    """Preserve owned/ambiguous endpoints; conservatively label unowned background.

    owner=-1 is clear background only with max GT IoU<0.05, center outside every
    GT box, and no positive-area overlap with any ignored raw annotation.
    All other unowned endpoints become unknown (-2); this never reassigns GTs.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    owner = np.asarray(owner, dtype=np.int64)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    ignore_boxes = np.asarray(ignore_boxes, dtype=np.float64).reshape(-1, 4)
    if owner.shape != (len(boxes),):
        raise ValueError("Expected one owner per candidate")
    lower, upper = _corners(boxes)
    max_iou = np.zeros(len(boxes), dtype=np.float64)
    center_inside = np.zeros(len(boxes), dtype=bool)
    ignored_overlap = np.zeros(len(boxes), dtype=bool)
    if len(gt_boxes):
        gt_lower, gt_upper = _corners(gt_boxes)
        intersection = np.maximum(0, np.minimum(upper[:, None], gt_upper[None])
                                  - np.maximum(lower[:, None], gt_lower[None])).prod(-1)
        union = boxes[:, 2:].prod(-1)[:, None] + gt_boxes[:, 2:].prod(-1)[None] - intersection
        max_iou = (intersection / np.maximum(union, np.finfo(np.float64).tiny)).max(-1)
        center_inside = ((boxes[:, None, :2] >= gt_lower[None])
                         & (boxes[:, None, :2] <= gt_upper[None])).all(-1).any(-1)
    if len(ignore_boxes):
        ignore_lower, ignore_upper = _corners(ignore_boxes)
        ignored_overlap = (np.minimum(upper[:, None], ignore_upper[None])
                           > np.maximum(lower[:, None], ignore_lower[None])).all(-1).any(-1)
    unowned = owner == -1
    clear = unowned & (max_iou < .05) & ~center_inside & ~ignored_overlap
    relation_owner = owner.copy()
    relation_owner[unowned & ~clear] = -2
    return {"relation_owner": relation_owner, "original_owner": owner.copy(),
            "clear_background": clear, "max_gt_iou": max_iou,
            "center_inside_gt": center_inside, "inside_or_overlapping_ignore": ignored_overlap}


def prepare_split(cache_dir, image_ids, annotation_json, raw_dir, output_dir):
    images = {int(image["id"]): image for image in json.loads(Path(annotation_json).read_text())["images"]}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"image_count": 0, "candidate_count": 0, "original_foreground": 0,
               "original_ambiguous": 0, "original_unowned": 0, "clear_background": 0,
               "new_unknown": 0, "relation_unknown": 0, "unowned_center_inside_gt": 0,
               "unowned_iou_at_least_0p05": 0, "unowned_overlapping_ignore": 0,
               "raw_ignore_box_count": 0,
               "annotation_json": str(Path(annotation_json).resolve()),
               "raw_annotation_dir": str(Path(raw_dir).resolve()),
               "cache_dir": str(Path(cache_dir).resolve())}
    for image_id in image_ids:
        metadata = images[int(image_id)]
        raw = Path(raw_dir) / (Path(metadata["file_name"]).stem + ".txt")
        ignored = read_ignore_boxes(raw, metadata["width"], metadata["height"])
        with np.load(Path(cache_dir) / f"{image_id}.npz", allow_pickle=False) as cache:
            if "image_id" in cache and int(cache["image_id"]) != int(image_id):
                raise ValueError("Cached image ID does not match its filename")
            values = classify_relation_owner(cache["boxes"], cache["owner"], cache["gt_boxes"], ignored)
        owner = values["original_owner"]
        unowned = owner == -1
        summary["image_count"] += 1
        summary["candidate_count"] += len(owner)
        summary["original_foreground"] += int((owner >= 0).sum())
        summary["original_ambiguous"] += int((owner == -2).sum())
        summary["original_unowned"] += int(unowned.sum())
        summary["clear_background"] += int(values["clear_background"].sum())
        summary["new_unknown"] += int((unowned & ~values["clear_background"]).sum())
        summary["relation_unknown"] += int((values["relation_owner"] == -2).sum())
        summary["unowned_center_inside_gt"] += int((unowned & values["center_inside_gt"]).sum())
        summary["unowned_iou_at_least_0p05"] += int((unowned & (values["max_gt_iou"] >= .05)).sum())
        summary["unowned_overlapping_ignore"] += int((unowned & values["inside_or_overlapping_ignore"]).sum())
        summary["raw_ignore_box_count"] += len(ignored)
        np.savez_compressed(output_dir / f"{image_id}.npz", image_id=np.int64(image_id),
                            **{key: values[key] for key in
                               ("relation_owner", "original_owner", "clear_background")})
        if summary["image_count"] % 256 == 0:
            print(f"{output_dir.name}: prepared {summary['image_count']}/{len(image_ids)}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-cache-root", type=Path, required=True)
    parser.add_argument("--validation-cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-annotation-json", type=Path, default=ARCHIVE_ANNOTATIONS / "train.json")
    parser.add_argument("--val-annotation-json", type=Path, default=ARCHIVE_ANNOTATIONS / "val.json")
    parser.add_argument("--train-raw-dir", type=Path, default=RAW_DATA / "VisDrone2019-DET-train/annotations")
    parser.add_argument("--val-raw-dir", type=Path, default=RAW_DATA / "VisDrone2019-DET-val/annotations")
    args = parser.parse_args()
    split = json.loads((args.training_cache_root / "split.json").read_text())
    train_ids = sorted(int(i) for i in split["fit_ids"] + split["calibration_ids"])
    if len(train_ids) != len(set(train_ids)):
        raise ValueError("Training and calibration cache IDs must be unique")
    val_ids = sorted(int(p.stem) for p in args.validation_cache_dir.glob("*.npz"))
    if not train_ids or not val_ids:
        raise ValueError("Both training and validation candidate caches are required")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"rule": "Preserve owner>=0 and original owner=-2. For owner=-1 require maxGT IoU<0.05, "
                      "center outside every GT (inclusive boundaries), and no positive-area intersection "
                      "with any raw score=0/category=0/category=11 rectangle; otherwise unknown=-2.",
              "ignore_note": "Raw ignore/other regions are used only to avoid false background negatives; "
                             "existing positive GT ownership is not changed. Owner=-1 is not a final detector FP label.",
              "training": prepare_split(args.training_cache_root / "cache", train_ids,
                                        args.train_annotation_json, args.train_raw_dir, args.output_dir / "train"),
              "validation": prepare_split(args.validation_cache_dir, val_ids,
                                          args.val_annotation_json, args.val_raw_dir, args.output_dir / "val")}
    (args.output_dir / "label_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
