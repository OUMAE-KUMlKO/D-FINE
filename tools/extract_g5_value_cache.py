#!/usr/bin/env python3
"""Cache frozen B frontend features from a fixed training-only subset."""

import argparse
import json
import sys
import time
from pathlib import Path

from extract_boundary_query_candidates import (
    extract_pool, check_full_forward, normalize_gt_boxes, require, write_json,
)


def run(args):
    import numpy as np
    import torch

    source = args.source.resolve(strict=True)
    sys.path.insert(0, str(source))
    from src.core import YAMLConfig
    from src.zoo.dfine.boundary_query_criterion import _make_labels, _pairwise_iou

    for name, module in list(sys.modules.items()):
        if name == "src" or name.startswith("src."):
            require(Path(module.__file__).resolve().is_relative_to(source / "src"),
                    f"Non-frozen module: {name}")
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    cache = root / "cache"
    cache.mkdir(exist_ok=True)
    require(not any(cache.glob("*.npz")), "Use an empty cache directory")
    cfg = YAMLConfig(str(args.config))
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    val = cfg.yaml_cfg["val_dataloader"]
    train = cfg.yaml_cfg["train_dataloader"]["dataset"]
    for key in ("img_folder", "ann_file"):
        val["dataset"][key] = train[key]
    val.pop("batch_size", None)
    val.update(total_batch_size=4, num_workers=4, shuffle=False, drop_last=False)
    model = cfg.model
    require(model.frontend.selection_only, "Expected selection-only B")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["ema"]["module"], strict=True)
    del checkpoint
    torch.save(model.frontend.representative_head.state_dict(), root / "initial_head.pth")
    model = model.to(args.device).float().eval()
    model.query_force_original_selection = False
    loader = cfg.val_dataloader
    all_ids = np.asarray(loader.dataset.ids)
    require(len(all_ids) == 6471, "Expected the 6471-image training dataset")
    chosen = np.random.default_rng(0).permutation(all_ids)[:2048]
    split = {"fit_ids": [int(x) for x in chosen[:1792]],
             "calibration_ids": [int(x) for x in chosen[1792:]],
             "source_annotation": train["ann_file"], "source_images": train["img_folder"],
             "sampling_seed": 0, "validation_used": False}
    write_json(root / "split.json", split)
    loader.dataset.ids = sorted(int(x) for x in chosen)
    state = []
    hook = model.frontend.fusion.register_forward_hook(
        lambda module, inputs, output: state.append(output.detach().cpu()))
    fields = ("ids", "boxes", "logits", "exists_logits", "representative_logits", "score",
              "selected_local", "neighbor_indices", "neighbor_valid", "relation_logits")
    count, started = 0, time.perf_counter()
    status = {"status": "running", "image_count": 0, "checkpoint": str(args.checkpoint),
              "source": str(source), "split": split, "precision": "float32",
              "original_requires_grad_flags_preserved": True, "optimizer_updates": 0}
    write_json(root / "status.json", status)
    try:
        with torch.no_grad(), torch.autocast(device_type=args.device.split(":")[0], enabled=False):
            for batch_index, (samples, targets) in enumerate(loader):
                state.clear()
                samples = samples.to(args.device).float()
                pool = extract_pool(model, samples, fields=fields)
                require(len(state) == 1, "Expected one frontend fused-state output")
                fused = state[0]
                if batch_index == 0:
                    status["full_forward_check"] = check_full_forward(model, samples, pool)
                    require(len(state) == 2 and torch.equal(fused, state[1]),
                            "Fused features differ from full native forward")
                    status["full_forward_check"]["fused_state_exact"] = True
                for row, target in enumerate(targets):
                    image_id = int(target["image_id"].item())
                    gt_boxes = normalize_gt_boxes(target, samples.shape[-2:])
                    labels = _make_labels(pool["boxes"][row], gt_boxes)
                    owner = labels["owner"]
                    quality = torch.zeros(len(owner), dtype=torch.float32)
                    if len(gt_boxes):
                        ious = _pairwise_iou(pool["boxes"][row], gt_boxes)
                        valid = owner >= 0
                        quality[valid] = ious[torch.arange(len(owner))[valid], owner[valid]]
                    values = {key: value[row].numpy() for key, value in pool.items()
                              if key != "selected_local"}
                    values["pool_ids"] = values.pop("ids")
                    np.savez_compressed(
                        cache / f"{image_id}.npz", **values, image_id=np.int64(image_id),
                        state=fused[row].numpy(), owner=owner.numpy(), quality=quality.numpy(),
                        gt_boxes=gt_boxes.numpy(), gt_labels=target["labels"].cpu().numpy(),
                        gt_area=target["area"].cpu().numpy())
                    count += 1
                if count % 128 == 0 or count == len(chosen):
                    status.update(image_count=count, elapsed_seconds=time.perf_counter() - started)
                    write_json(root / "status.json", status)
                    print(f"Cached {count}/{len(chosen)} training images", flush=True)
    finally:
        hook.remove()
    require(count == 2048, "Incomplete training subset")
    status.update(status="completed", image_count=count, elapsed_seconds=time.perf_counter() - started)
    write_json(root / "status.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
