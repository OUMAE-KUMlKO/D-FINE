#!/usr/bin/env python3
"""Extract frozen G5 encoder/frontend candidates for offline swap diagnosis."""

import argparse
import importlib
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path


EXPECTED_IMAGES = 548
NUM_QUERIES = 300
POOL_SIZE = 1200
NUM_CLASSES = 10
POOL_FIELDS = ("ids", "boxes", "logits", "representative_logits", "score", "selected_local")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def normalize_gt_boxes(target, image_size):
    """Convert validation XYXY BoundingBoxes; retain original-image area separately."""
    import torch

    boxes = target["boxes"]
    require(getattr(getattr(boxes, "format", None), "name", None) == "XYXY",
            "Validation GT boxes must carry XYXY BoundingBoxes metadata")
    require(tuple(getattr(boxes, "canvas_size", ())) == tuple(image_size),
            "GT canvas_size differs from the resized validation image")
    boxes = boxes.as_subclass(torch.Tensor).detach().cpu().float().reshape(-1, 4)
    height, width = image_size
    require(bool(torch.isfinite(boxes).all()), "Nonfinite validation GT boxes")
    require(bool((boxes[:, 2:] >= boxes[:, :2]).all()), "Invalid XYXY validation GT boxes")
    center = (boxes[:, :2] + boxes[:, 2:]) * 0.5
    size = boxes[:, 2:] - boxes[:, :2]
    return torch.cat((center, size), dim=-1) / boxes.new_tensor([width, height, width, height])


def extract_pool(model, samples, fields=POOL_FIELDS):
    """Match the decoder's encoder initialization, then stop before decoder layers."""
    import torch

    features = model.encoder(model.backbone(samples))
    decoder = model.decoder
    memory, spatial_shapes = decoder._get_encoder_input(features)
    if decoder.eval_spatial_size is None:
        anchors, valid_mask = decoder._generate_anchors(spatial_shapes, device=memory.device)
    else:
        anchors, valid_mask = decoder.anchors, decoder.valid_mask
    if memory.shape[0] > 1:
        anchors = anchors.repeat(memory.shape[0], 1, 1)
    memory = decoder.enc_output(valid_mask.to(memory.dtype) * memory)
    logits = decoder.enc_score_head(memory)
    pool = model.frontend(
        memory, logits, anchors, features[0], decoder.enc_bbox_head, spatial_shapes,
        force_original_selection=False,
    )["pool"]
    require(memory.dtype == torch.float32 and logits.dtype == torch.float32,
            "Candidate extraction must run in FP32")
    require(torch.equal(pool["ids"][:, :NUM_QUERIES], logits.amax(-1).topk(NUM_QUERIES, dim=1).indices),
            "Pool prefix differs from the native class Top300")
    require(not torch.count_nonzero(pool["delta_content"]).item()
            and not torch.count_nonzero(pool["delta_box"]).item(),
            "Selection-only extraction requires zero content/box residuals")
    return {key: pool[key].detach().cpu() for key in fields}


def check_full_forward(model, samples, extracted):
    """Audit the first batch against a complete native model forward."""
    import torch

    captured = []

    def capture(frontend, inputs, output):
        captured.append({key: output["pool"][key].detach().cpu().clone() for key in POOL_FIELDS})

    hook = model.frontend.register_forward_hook(capture)
    try:
        model(samples)
    finally:
        hook.remove()
    require(len(captured) == 1, "Full forward must invoke the frontend exactly once")
    result = {"rtol": 1e-6, "atol": 1e-7, "fields": {}}
    for key in POOL_FIELDS:
        expected, actual = captured[0][key], extracted[key]
        exact = torch.equal(expected, actual)
        require(expected.shape == actual.shape, f"Full-forward audit shape mismatch for {key}")
        if key in ("ids", "selected_local"):
            require(exact, f"Full-forward audit index mismatch for {key}")
            result["fields"][key] = {"exact": exact}
        else:
            maximum = float((expected - actual).abs().max())
            require(torch.allclose(expected, actual, rtol=result["rtol"], atol=result["atol"]),
                    f"Full-forward audit failed for {key}: max_abs_difference={maximum}")
            result["fields"][key] = {"exact": exact, "max_abs_difference": maximum}
    return result


def run(args, status):
    source = args.source.resolve(strict=True)
    require((source / "src" / "__init__.py").is_file(), "--source must contain frozen src/")
    sys.path.insert(0, str(source))
    import numpy as np
    import torch
    from src.core import YAMLConfig
    from src.zoo.dfine.boundary_query_criterion import _make_labels

    source_root = source / "src"
    for name, module in list(sys.modules.items()):
        if name == "src" or name.startswith("src."):
            filename = getattr(module, "__file__", None)
            require(filename is not None and Path(filename).resolve().is_relative_to(source_root),
                    f"Imported {name} outside frozen source: {filename}")
    imported_sources = {
        name: str(Path(importlib.import_module(name).__file__).resolve())
        for name in ("src", "src.core.yaml_config", "src.zoo.dfine.boundary_query",
                     "src.zoo.dfine.boundary_query_frontend", "src.zoo.dfine.boundary_query_criterion")
    }
    device = torch.device(args.device)
    require(not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1,
            "Extraction requires one process and one validation loader")
    cfg = YAMLConfig(str(args.config.resolve(strict=True)))
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    val_cfg = cfg.yaml_cfg["val_dataloader"]
    val_cfg.pop("batch_size", None)
    val_cfg.update(total_batch_size=4, shuffle=False, drop_last=False, num_workers=args.num_workers)
    model = cfg.model
    require(model.frontend.selection_only and model.frontend.pool_size == POOL_SIZE,
            "Expected selection-only frontend with 1200 candidates")
    require(model.frontend.delta_content_head is None and model.frontend.delta_box_head is None,
            "Selection-only model must not have residual heads")
    require(model.decoder.num_queries == NUM_QUERIES and model.decoder.num_layers == 6
            and model.decoder.eval_idx == 5 and model.decoder.num_classes == NUM_CLASSES,
            "Expected 300 queries, six decoder layers, and ten classes")
    require(not getattr(model, "requires_gt", False), "GT-guided selection is not allowed")
    checkpoint = torch.load(args.checkpoint.resolve(strict=True), map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["ema"]["module"], strict=True)
    checkpoint_info = {key: checkpoint.get(key) for key in
                       ("date", "epoch", "last_epoch", "completed_epochs", "metrics")}
    reference_ap = checkpoint_info["metrics"]["coco_eval_bbox"][0]
    epoch = int(checkpoint.get("epoch", checkpoint.get("last_epoch", -1)))
    del checkpoint
    model = model.to(device).float().eval()
    model.query_force_original_selection = False
    loader = cfg.val_dataloader
    expected_ids = [int(image_id) for image_id in loader.dataset.ids]
    require(len(expected_ids) == EXPECTED_IMAGES and len(set(expected_ids)) == EXPECTED_IMAGES,
            f"Expected exactly {EXPECTED_IMAGES} unique validation images")
    require(loader.batch_size == 4 and not loader.drop_last
            and isinstance(loader.sampler, torch.utils.data.SequentialSampler),
            "Expected sequential validation batches of four without dropping images")
    replay_path = args.replay_results.resolve(strict=True) / "representative_rerank/per_image_replacements.json"
    replay_records = json.loads(replay_path.read_text())
    require([int(record["image_id"]) for record in replay_records] == expected_ids,
            "Replay image coverage/order differs from this validation dataset")
    replay_counts = {int(record["image_id"]): int(record["replacement_count"]) for record in replay_records}
    cache_dir = args.output_dir / "cache"
    cache_dir.mkdir(exist_ok=True)
    require(not any(cache_dir.glob("*.npz")), "Cache directory already contains candidates; use an empty output directory")
    summary = {
        "source": str(source), "config": str(args.config.resolve()),
        "checkpoint": str(args.checkpoint.resolve()), "imported_sources": imported_sources,
        "checkpoint_metadata": checkpoint_info, "checkpoint_epoch": epoch,
        "reference_AP": reference_ap, "reference_AP_points": reference_ap * 100,
        "evaluation": {"device": str(device), "precision": "float32", "batch_size": 4,
                       "shuffle": False, "drop_last": False, "num_workers": args.num_workers,
                       "num_queries": NUM_QUERIES, "pool_size": POOL_SIZE,
                       "representative_logit_coefficient": 0.5,
                       "query_force_original_selection": False},
        "box_format": "normalized cxcywh; GT converted from resized XYXY BoundingBoxes",
        "gt_area_units": "original-image pixels squared, unchanged target['area']",
        "representative_target_source": "frozen src.zoo.dfine.boundary_query_criterion._make_labels",
        "gt_use": "Offline labels only, never supplied to model or candidate ranking",
        "expected_image_ids": expected_ids, "per_image": [],
    }
    write_json(args.output_dir / "extraction.json", summary)
    print(f"Loaded frozen EMA strictly: epoch={epoch}, reference AP={reference_ap * 100:.6f}, "
          f"images={len(expected_ids)}", flush=True)
    started = time.perf_counter()
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        for batch_index, (samples, targets) in enumerate(loader):
            require(tuple(samples.shape[-2:]) == (640, 640), "Expected 640x640 validation input")
            samples = samples.to(device).float()
            pool = extract_pool(model, samples)
            require(tuple(pool["boxes"].shape) == (len(targets), POOL_SIZE, 4)
                    and tuple(pool["logits"].shape) == (len(targets), POOL_SIZE, NUM_CLASSES)
                    and tuple(pool["selected_local"].shape) == (len(targets), NUM_QUERIES),
                    "Unexpected frontend candidate dimensions")
            if batch_index == 0:
                summary["full_forward_check"] = check_full_forward(model, samples, pool)
                summary["full_forward_check"]["image_ids"] = [int(t["image_id"].item()) for t in targets]
                write_json(args.output_dir / "extraction.json", summary)
                print("First-batch full-forward frontend comparison passed", flush=True)
            for index, target in enumerate(targets):
                image_id = int(target["image_id"].item())
                gt_boxes = normalize_gt_boxes(target, samples.shape[-2:])
                labels = target["labels"].detach().cpu().long()
                area = target["area"].detach().cpu()
                require(len(gt_boxes) == len(labels) == len(area), "GT box/label/area lengths differ")
                require(bool(((labels >= 0) & (labels < NUM_CLASSES)).all()), "Expected original labels 0..9")
                representative = _make_labels(pool["boxes"][index], gt_boxes)["representative"].bool()
                selected = pool["selected_local"][index].numpy()
                replacement_count = int((selected >= NUM_QUERIES).sum())
                np.savez_compressed(
                    cache_dir / f"{image_id}.npz", image_id=np.int64(image_id),
                    pool_ids=pool["ids"][index].numpy(), boxes=pool["boxes"][index].numpy(),
                    logits=pool["logits"][index].numpy(),
                    representative_logits=pool["representative_logits"][index].numpy(),
                    score=pool["score"][index].numpy(), original_indices=np.arange(NUM_QUERIES),
                    reranked_indices=selected, gt_boxes=gt_boxes.numpy(), gt_labels=labels.numpy(),
                    gt_area=area.numpy(), representative_targets=representative.numpy(),
                )
                summary["per_image"].append({"image_id": image_id, "gt_count": len(gt_boxes),
                                             "replacement_count": replacement_count,
                                             "replay_replacement_count": replay_counts[image_id]})
            status.update(stage="extracting", image_count=len(summary["per_image"]), updated_at=timestamp())
            write_json(args.output_dir / "status.json", status)
            if (batch_index + 1) % 10 == 0 or len(summary["per_image"]) == EXPECTED_IMAGES:
                print(f"Extracted {len(summary['per_image'])}/{EXPECTED_IMAGES} images", flush=True)
    actual_ids = [record["image_id"] for record in summary["per_image"]]
    require(actual_ids == expected_ids, "Extracted validation image coverage/order differs from dataset")
    counts = [record["replacement_count"] for record in summary["per_image"]]
    mismatches = [record for record in summary["per_image"]
                  if record["replacement_count"] != record["replay_replacement_count"]]
    summary.update(image_count=len(actual_ids), image_ids=actual_ids,
                   gt_count=sum(record["gt_count"] for record in summary["per_image"]),
                   replacements_total=sum(counts), replacements_mean_per_image=sum(counts) / len(counts),
                   replacements_max_per_image=max(counts), images_with_replacements=sum(c > 0 for c in counts),
                   extraction_seconds=time.perf_counter() - started,
                   replay_comparison={"source": str(replay_path), "all_counts_match": not mismatches,
                                      "mismatch_count": len(mismatches), "mismatches": mismatches})
    write_json(args.output_dir / "extraction.json", summary)
    require(not mismatches, f"Replacement counts differ from replay on {len(mismatches)} images")
    status.update(stage="analyzing", updated_at=timestamp())
    write_json(args.output_dir / "status.json", status)
    sys.path.insert(0, str(Path(__file__).resolve().parent / "analysis"))
    from g5_candidate_swap_diagnostics import analyze_cache
    analyze_cache(cache_dir, args.output_dir / "analysis")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Frozen source directory containing src/")
    parser.add_argument("--config", required=True, type=Path, help="Effective training YAML configuration")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Fixed best.pth containing ema.module")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--replay-results", required=True, type=Path, help="Existing selection replay results directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    status = {"status": "running", "stage": "loading", "started_at": timestamp(), "image_count": 0}
    write_json(args.output_dir / "status.json", status)
    started = time.perf_counter()
    try:
        run(args, status)
    except BaseException as exc:
        status.update(status="failed", finished_at=timestamp(), error=str(exc),
                      traceback=traceback.format_exc(), elapsed_seconds=time.perf_counter() - started)
        write_json(args.output_dir / "status.json", status)
        raise
    status.update(status="completed", stage="completed", finished_at=timestamp(),
                  elapsed_seconds=time.perf_counter() - started)
    write_json(args.output_dir / "status.json", status)
    print(f"Saved candidate extraction and analysis: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
